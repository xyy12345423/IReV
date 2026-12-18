"""Original MIntRec label order and task-specific hyperparameters."""

LABELS = ['Complain', 'Praise', 'Apologise', 'Thank', 'Criticize', 'Agree', 'Taunt', 'Flaunt', 'Joke', 'Oppose', 'Comfort', 'Care', 'Inform', 'Advise', 'Arrange', 'Introduce', 'Leave', 'Prevent', 'Greet', 'Ask for help']
EMOTION = ['Complain', 'Praise', 'Apologise', 'Thank', 'Criticize', 'Care', 'Agree', 'Taunt', 'Flaunt', 'Joke', 'Oppose']

CONFIG = {}

CONFIG["text_bert"] = dict(
    eval_monitor='f1',
    train_batch_size=16,
    eval_batch_size=8,
    test_batch_size=8,
    wait_patience=8,
    num_train_epochs=100,
    warmup_proportion=0.1,
    lr=2e-05,
    weight_decay=0.1,
)
CONFIG["text_bert_bi"] = dict(CONFIG["text_bert"],
    lr=1e-05,
)

CONFIG["mag_bert"] = dict(
    need_aligned=True,
    eval_monitor='f1',
    train_batch_size=16,
    eval_batch_size=8,
    test_batch_size=8,
    wait_patience=8,
    num_train_epochs=100,
    beta_shift=0.005,
    dropout_prob=0.5,
    warmup_proportion=0.1,
    lr=2e-05,
    aligned_method='ctc',
    weight_decay=0.03,
)
CONFIG["mag_bert_bi"] = dict(CONFIG["mag_bert"],
    beta_shift=0.04,
    lr=1e-05,
    weight_decay=0.1,
)

CONFIG["mult_bert"] = dict(
    need_aligned=False,
    eval_monitor='f1',
    train_batch_size=16,
    eval_batch_size=8,
    test_batch_size=8,
    wait_patience=8,
    num_train_epochs=100,
    dst_feature_dims=120,
    nheads=8,
    n_levels=8,
    attn_dropout=0.0,
    attn_dropout_v=0.2,
    attn_dropout_a=0.2,
    relu_dropout=0.0,
    embed_dropout=0.1,
    res_dropout=0.0,
    output_dropout=0.2,
    text_dropout=0.4,
    grad_clip=0.5,
    attn_mask=True,
    conv1d_kernel_size_l=5,
    conv1d_kernel_size_v=1,
    conv1d_kernel_size_a=1,
    lr=3e-05,
)
CONFIG["mult_bert_bi"] = dict(CONFIG["mult_bert"],
    nheads=10,
    n_levels=5,
    attn_dropout=0.1,
    attn_dropout_v=0.1,
    relu_dropout=0.1,
    res_dropout=0.1,
    grad_clip=0.4,
    conv1d_kernel_size_a=2,
    lr=1e-05,
)

CONFIG["misa_bert"] = dict(
    need_aligned=False,
    eval_monitor='f1',
    train_batch_size=16,
    eval_batch_size=8,
    test_batch_size=8,
    wait_patience=8,
    num_train_epochs=100,
    rnncell='lstm',
    use_cmd_sim=False,
    reverse_grad_weight=0.8,
    hidden_size=256,
    dropout_rate=0.1,
    diff_weight=0.7,
    sim_weight=0.7,
    recon_weight=0.6,
    lr=3e-05,
    grad_clip=-1.0,
    gamma=0.5,
)
CONFIG["misa_bert_bi"] = dict(CONFIG["misa_bert"],
    dropout_rate=0.0,
    diff_weight=0.6,
    sim_weight=0.6,
    recon_weight=0.7,
    lr=2e-05,
    gamma=0.3,
)
