import dashscope
from dashscope import MultiModalConversation
import base64
from typing import List, Dict
import os

# 设置API密钥
dashscope.api_key = "sk-11eb0e3c7c7c4fcfa297d863b913f378"


# dashscope.base_url="https://dashscope.aliyuncs.com/compatible-mode/v1"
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
        print("\n" + "=" * 50)
        print("对话历史:")
        print("=" * 50)
        for i, message in enumerate(self.conversation_history):
            role = message["role"]
            content = message["content"]

            if role == "user":
                print(f"\n用户[{i // 2 + 1}]:")
                for item in content:
                    if "text" in item:
                        print(f"  文本: {item['text']}")
                    elif "image" in item:
                        print(f"  图片: [已上传]")
            else:
                for item in content:
                    if "text" in item:
                        print(f"\n助手[{i // 2 + 1}]: {item['text']}")
        print("=" * 50)


def main():
    # 创建对话实例
    conversation = QwenVLConversation()

    print("Qwen-VL 多轮对话示例")
    print("输入 'quit' 退出程序")
    print("输入 'history' 查看对话历史")
    print("-" * 50)

    # 第一轮：上传图片并提问
    image_path = input("请输入图片路径: ").strip()

    if not os.path.exists(image_path):
        print("图片文件不存在！")
        return

    first_prompt = input("请输入对图片的提问 (默认: 描述这幅图片): ").strip()
    if not first_prompt:
        first_prompt = "描述这幅图片"

    print("\n正在处理图片和问题...")

    # 添加图片和问题
    conversation.add_image_message(image_path, first_prompt)

    # 获取第一轮回复
    first_response = conversation.get_response()
    print(f"\n助手回复: {first_response}")

    # 后续多轮对话
    while True:
        user_input = input("\n请输入你的问题 (或输入 'quit' 退出): ").strip()

        if user_input.lower() == 'quit':
            break
        elif user_input.lower() == 'history':
            conversation.print_conversation_history()
            continue
        elif not user_input:
            print("输入不能为空！")
            continue

        # 添加用户问题
        conversation.add_text_message(user_input)

        # 获取回复
        response = conversation.get_response()
        print(f"\n助手回复: {response}")


if __name__ == "__main__":
    main()