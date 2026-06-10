from libs.data import data
from libs.config import cfg_setting

#Configurations#
all_cfgs = cfg_setting()

# Data Initialization
prepare_data = data(all_cfgs)

# Model Initialization
exec("from {task_type}.{model_name}.model import {model_name}".format(task_type = all_cfgs.task_type, model_name = all_cfgs.model_name))
exec("split = {model_name}(all_cfgs)".format(model_name = all_cfgs.model_name))

# Training
train_loader, test_loader = prepare_data.get_data()
exec("split.{}(train_loader, test_loader)".format(all_cfgs.phase))
