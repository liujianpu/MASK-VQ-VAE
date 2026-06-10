
device_cfgs = dict(
    device = "cuda:0",
    cudnn_benchmark= True
)

# device_cfgs = dict(
#     device = "cpu",
#     cudnn_benchmark= False
# )

task_cfgs = dict(
    task_type = "model",
    model_name = "Mask_VQ_VAE",  # choices: pix2pix, BID, DeepDecomp,Mask_VQ_VAE
    phase = "train",
    nc = 3,
    train_with_test = True,
    test_interval = 1,
)

file_cfgs = dict(
    output_dir = "../output_ljp",
    imgs_savepath = '../output_ljp',
    log_cfgs = dict(
        save_log = True,
    ),
    weight_cfgs = dict(
        save_weight = True,
        load_weight = False,
        weight_loadpath = "../weights/MASK-VQ-VAE.pth",
    ),
    img_cfgs = dict(
        save_imgs = True,
    )
)
