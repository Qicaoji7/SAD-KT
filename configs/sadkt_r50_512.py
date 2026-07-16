"""SAD-KT detector configuration for MMDetection 3.1.0."""

_base_ = "mmdet::deformable_detr/deformable-detr_r50_16xb2-50e_coco.py"

custom_imports = dict(
    imports=[
        "sadkt.mmdet_plugin.dataset",
        "sadkt.mmdet_plugin.detector",
    ],
    allow_failed_imports=False,
)

data_root = "data/grazpedwri/"
prior_path = "data/grazpedwri/priors.npz"

model = dict(
    type="EpiphysisAwareDeformableDETR",
    prior_path=prior_path,
    gamma_init=1.0,
    data_preprocessor=dict(
        type="DetDataPreprocessor",
        mean=[127.5, 127.5, 127.5],
        std=[63.75, 63.75, 63.75],
        bgr_to_rgb=True,
        pad_size_divisor=1,
    ),
    bbox_head=dict(num_classes=1),
)

train_pipeline = [
    dict(type="LoadImageFromFile", color_type="color"),
    dict(type="LoadAnnotations", with_bbox=True),
    dict(type="RandomFlip", prob=0.5),
    dict(type="Resize", scale=(512, 512), keep_ratio=True),
    dict(type="Pad", size=(512, 512), pad_val=dict(img=(0, 0, 0))),
    dict(
        type="PackDetInputs",
        meta_keys=(
            "img_id",
            "img_path",
            "ori_shape",
            "img_shape",
            "scale_factor",
            "flip",
            "flip_direction",
            "age_years",
            "site",
            "patient_id",
        ),
    ),
]

test_pipeline = [
    dict(type="LoadImageFromFile", color_type="color"),
    dict(type="LoadAnnotations", with_bbox=True),
    dict(type="Resize", scale=(512, 512), keep_ratio=True),
    dict(type="Pad", size=(512, 512), pad_val=dict(img=(0, 0, 0))),
    dict(
        type="PackDetInputs",
        meta_keys=(
            "img_id",
            "img_path",
            "ori_shape",
            "img_shape",
            "scale_factor",
            "age_years",
            "site",
            "patient_id",
        ),
    ),
]

train_dataloader = dict(
    batch_size=4,
    dataset=dict(
        type="SADKTCocoDataset",
        data_root=data_root,
        ann_file="annotations/train.json",
        data_prefix=dict(img="images/"),
        pipeline=train_pipeline,
    ),
)
val_dataloader = dict(
    dataset=dict(
        type="SADKTCocoDataset",
        data_root=data_root,
        ann_file="annotations/validation.json",
        data_prefix=dict(img="images/"),
        pipeline=test_pipeline,
    )
)
test_dataloader = dict(
    dataset=dict(
        type="SADKTCocoDataset",
        data_root=data_root,
        ann_file="annotations/test.json",
        data_prefix=dict(img="images/"),
        pipeline=test_pipeline,
    )
)

val_evaluator = dict(
    type="CocoMetric",
    ann_file=data_root + "annotations/validation.json",
    metric="bbox",
)
test_evaluator = dict(
    type="CocoMetric",
    ann_file=data_root + "annotations/test.json",
    metric="bbox",
)

train_cfg = dict(type="EpochBasedTrainLoop", max_epochs=50, val_interval=1)
optim_wrapper = dict(
    optimizer=dict(type="AdamW", lr=1e-4, weight_decay=1e-4),
    paramwise_cfg=dict(
        custom_keys={
            "backbone": dict(lr_mult=0.1),
            "sampling_offsets": dict(lr_mult=0.1),
            "reference_points": dict(lr_mult=0.1),
        }
    ),
)
param_scheduler = [
    dict(
        type="MultiStepLR",
        begin=0,
        end=50,
        by_epoch=True,
        milestones=[40],
        gamma=0.1,
    )
]
