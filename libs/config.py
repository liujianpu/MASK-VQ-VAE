import argparse
import os
import importlib.util
import pdb
def import_config(module_path):
    """ 动态导入 Python 配置文件 """
    spec = importlib.util.spec_from_file_location("config", module_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module

def cfg_setting():
    cfg_file_path = "./cfgs"
    parser = argparse.ArgumentParser()

    if not os.path.isdir(cfg_file_path):
        raise ValueError(f"{cfg_file_path} 不是一个有效的目录！")

    # 解析 cfgs 目录下的所有配置文件
    for root, _, files in os.walk(cfg_file_path):
        py_files = [f for f in files if f.endswith(".py")]
        for cfg in py_files:
            cfg_path = os.path.join(root, cfg)
            config_module = import_config(cfg_path)
            for name, element in vars(config_module).items():
                if not name.startswith("__") and isinstance(element, dict):
                    for var_key, var_value in element.items():
                        parser.add_argument(f'--{var_key}', default=var_value)

    # 解析初步的参数
    all_cfgs = parser.parse_args()

    # 动态导入模型配置
    model_cfg_path = f"./{all_cfgs.task_type}/{all_cfgs.model_name}/model_cfgs.py"
    # pdb.set_trace()
    if not os.path.exists(model_cfg_path):
        raise ValueError(f"模型配置文件 {model_cfg_path} 不存在！")

    model_cfgs = import_config(model_cfg_path)
    for name, element in vars(model_cfgs).items():
        if not name.startswith("__") and isinstance(element, dict):
            for var_key, var_value in element.items():
                parser.add_argument(f'--{var_key}', default=var_value)

    return parser.parse_args()
