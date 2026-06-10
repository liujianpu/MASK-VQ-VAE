base_tr_cfgs = dict(
    batchsize = 16,
    lr=2e-4,
    epochs = 100,
    beta1 = 0.5,
)


transform_cfgs = dict(
    aug_methods = []  #choise:CenterCrop,Pad,RandomHorizontalFlip,RandomVerticalFlip,RandomResizedCrop，RHF，RVF，RandomCrop
)

# center_crop_cfgs = dict(
#     CS = 128
# )

# resize_cfgs = dict(
#     resize = 128
# )

# RHF_cfgs = dict(
#     pRHF = 0.5
# )

# RVF_cfgs = dict(
#     pRVF = 0.5
# )
# random_crop_cfgs = dict(
#     RCS = 96
# )