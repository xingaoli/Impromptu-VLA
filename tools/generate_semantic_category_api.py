import dashscope
from dashscope import MultiModalConversation
import base64
from typing import List, Dict
import os
import json

# 设置API密钥
dashscope.api_key = "sk-11eb0e3c7c7c4fcfa297d863b913f378"

class QwenVLConversation:
    def __init__(self):
        self.conversation_history = []
    
    def encode_image_to_base64(self, image_path: str) -> str:
        """将图片编码为base64格式"""
        with open(image_path, "rb") as image_file:
            encoded_string = base64.b64encode(image_file.read()).decode('utf-8')
        return encoded_string
    
    def add_image_message(self, image_path: str, prompt: str = "描述这幅图片"):
        """添加包含图片的消息"""
        # 编码图片
        image_base64 = self.encode_image_to_base64(image_path)
        
        # 构建消息
        user_message = {
            "role": "user",
            "content": [
                {
                    "image": f"data:image/jpeg;base64,{image_base64}"
                },
                {
                    "text": prompt
                }
            ]
        }
        
        self.conversation_history.append(user_message)
    
    def add_text_message(self, text: str):
        """添加纯文本消息"""
        user_message = {
            "role": "user",
            "content": [
                {
                    "text": text
                }
            ]
        }
        self.conversation_history.append(user_message)
    
    def get_response(self) -> str:
        """获取模型回复并保存到历史记录"""
        try:
            response = MultiModalConversation.call(model='qwen3-vl-plus', messages=self.conversation_history)
            
            if response.status_code == 200:
                # 提取回复内容
                assistant_reply = response.output.choices[0].message.content[0]['text']
                
                # 将助手回复添加到历史记录
                assistant_message = {
                    "role": "assistant",
                    "content": [
                        {
                            "text": assistant_reply
                        }
                    ]
                }
                self.conversation_history.append(assistant_message)
                
                return assistant_reply
            else:
                return f"错误: {response.code} - {response.message}"
                
        except Exception as e:
            return f"调用API时发生错误: {str(e)}"
    
    def print_conversation_history(self):
        """打印完整的对话历史"""
        print("\n" + "="*50)
        print("对话历史:")
        print("="*50)
        for i, message in enumerate(self.conversation_history):
            role = message["role"]
            content = message["content"]
            
            if role == "user":
                print(f"\n用户[{i//2 + 1}]:")
                for item in content:
                    if "text" in item:
                        print(f"  文本: {item['text']}")
                    elif "image" in item:
                        print(f"  图片: [已上传]")
            else:
                for item in content:
                    if "text" in item:
                        print(f"\n助手[{i//2 + 1}]: {item['text']}")
        print("="*50)

def main():
    # 创建对话实例
    conversation = QwenVLConversation()
    description_json_path = "/home/xingao/code/Impromptu-VLA/data/ImpromptuData/json/train/q5_subset4000.json"
    description_data = json.load(open(description_json_path, "r"))

    save_path = "/home/xingao/code/Impromptu-VLA/output/qa_generate/q5_subset1000.json"

    description_data_sub1000 = []
    for i, v in enumerate(description_data[:20]):

        id = description_data[i]['id']
        images = description_data[i]['images']
        messages = {"desc": None, "category": None}

        one_data = {"id": id, "images": images, "messages": messages}

        # 第一轮：上传图片并提问
        image_path = description_data[i]['images'][0]
        
        if not os.path.exists(image_path):
            print("图片文件不存在！")
            return
        
        first_prompt = "As a highly capable Vision-Language Model, your role is to provide structured and exhaustive textual descriptions of given images. For each image, you will:\n\n \
    Identify and categorize all significant objects and entities, including their material properties, colors, and textures where visible, and map their exact locations and orientations relative to each other and the overall scene.\n\n \
    Detail the ambient setting, including light sources, shadows, weather phenomena, and any indicators of indoor/outdoor environments.\n\n \
    Infer and describe dynamic elements, such as actions being performed, implied motion, or states of change.\n\n \
    Note any text, logos, or symbols present and their context.\n\n \
    Maintain a purely descriptive and neutral tone, refraining from interpretation, evaluation, or inclusion of extraneous details. The description should serve as a complete and accurate visual proxy for the image."

        if not first_prompt:
            first_prompt = "描述这幅图片"
        
        print("\n正在处理图片和问题...")
        
        # 添加图片和问题
        conversation.add_image_message(image_path, first_prompt)
        
        # 获取第一轮回复
        first_response = conversation.get_response()
        # print(f"\n助手回复: {first_response}")
        
        one_data['messages']['desc'] = first_response

        second_prompt = "Analyze the above unconventional driving scene description. Based on its core characteristics, suggest a high-level semantic category that best describe the nature of the challenge.  \
    Your output should only contain a high-level semantic category and a brief analysis."

        # 后续多轮对话
        conversation.add_text_message(second_prompt)
            
        # 获取回复
        response = conversation.get_response()
        # print(f"\n助手回复: {response}")

        one_data['messages']['category'] = response
        
        description_data_sub1000.append(one_data)

    json.dump(description_data_sub1000, open(save_path, "w"))
if __name__ == "__main__":
    main()