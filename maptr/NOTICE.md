# Upstream code

The UATP MapTR files extend [MapUncertaintyPrediction](https://github.com/alfredgu001324/MapUncertaintyPrediction) at revision `0a11ee4b925e4967f2f889079d4086b663d396dc`. Its MapTR component retains the [MapTR license](LICENSE). The training and data preparation tools come from the pinned checkout. The UATP files adapt the MapTR detector, map head, decoder output, configuration and evaluation entry point.

The [UATP adaptor](../adaptor/uatp_adaptor.py) derives its nuScenes trajectory preparation from MapUncertaintyPrediction under the [upstream license](../adaptor/LICENSE).
