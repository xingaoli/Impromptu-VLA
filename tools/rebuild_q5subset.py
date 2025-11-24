import json

sub_description_json_path = "/home/xingao/code/Impromptu-VLA/data/q5_subset4000.json"
sub_description_data = json.load(open(sub_description_json_path, "r"))
print(sub_description_data[0])
new_sub_description_json_path = "/home/xingao/code/Impromptu-VLA/data/q5_subset4000.json"
img_token = "\n<image>\n"
desc_prompt = "As a highly capable Vision-Language Model, your role is to provide structured and exhaustive textual descriptions of given images. For each image, you will: \n\
Identify and categorize all significant objects and entities, including their material properties, colors, and textures where visible, and map their exact locations and orientations relative to each other and the overall scene. \n\
Detail the ambient setting, including light sources, shadows, weather phenomena, and any indicators of indoor/outdoor environments. \n\
Infer and describe dynamic elements, such as actions being performed, implied motion, or states of change. \n\
Note any text, logos, or symbols present and their context. \n\
Maintain a purely descriptive and neutral tone, refraining from interpretation, evaluation, or inclusion of extraneous details. The description should serve as a complete and accurate visual proxy for the image."

desc_prompt = img_token + desc_prompt
new_sub_desc_data = []
for i, v in enumerate(sub_description_data):
    message = [{"role": "user", 'content': desc_prompt}, {'role': 'assistant', 'content': ''}]
    one_sample = {"id": v["id"], "images": v["images"], "messages": message}
    new_sub_desc_data.append(one_sample)
    json.dump(new_sub_desc_data, open(new_sub_description_json_path, "w"))