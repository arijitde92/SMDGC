import monai

from . import config as C


def build_unet():
    """3D residual UNet that outputs one logit map per class (background + three subfields)."""
    return monai.networks.nets.UNet(
        spatial_dims=3,
        in_channels=len(C.MODALITIES),
        out_channels=C.N_CLASSES,
        channels=C.UNET_CHANNELS,
        strides=C.UNET_STRIDES,
        num_res_units=C.UNET_NUM_RES_UNITS,
    )
