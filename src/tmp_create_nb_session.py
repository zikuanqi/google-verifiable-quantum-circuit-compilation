# -*- coding: utf-8 -*-
from kagglesdk.kernels.types.kernels_api_service import ApiCreateKernelSessionRequest
from kagglesdk.kaggle_http_client import KaggleHttpClient

slug = "zikuanqi/qcc-signed-digit-invsqrt-12x-notebook"
try:
    with KaggleHttpClient() as client:
        from kagglesdk.kernels.services.kernels_api_service import KernelsApiClient
        api = KernelsApiClient(client)
        sreq = ApiCreateKernelSessionRequest()
        sreq.slug = slug
        sreq.kernel_type = "notebook"
        sreq.language = "python"
        sreq.enable_internet = True
        op = api.create_kernel_session(sreq)
        print("session:", op)
except Exception as e:
    r = getattr(e, "response", None)
    print("ERR", str(e)[:300])
    print("BODY", (r.text[:1000] if r is not None else ""))
