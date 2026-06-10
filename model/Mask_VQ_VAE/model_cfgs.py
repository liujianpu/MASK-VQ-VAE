network_cfgs = dict(
    input_size = 128,
    input_nc = 3,
    output_nc = 3,
    hidden_dim = 128,
    num_residual = 2,
    num_embeddings = 512,
    embedding_dim = 32,
    commitment_cost = 0.25,
    color_mask = True,
    alpha = 1.0,
    beta = 0.5,
    gamma = 0.25,
    delta = 0.25,
)

pretrain_cfgs = dict(
    init_list = ["model"],
)
