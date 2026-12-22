# -*- coding: utf-8 -*-
"""Publish an ipynb as a public Kaggle notebook (kernel_type=notebook) and run it.

Usage: python src/kaggle_notebook_publish.py <ipynb> <slug> [--title TEXT] [--run]
"""
from __future__ import annotations

import sys

from kagglesdk.kernels.types.kernels_api_service import (
    ApiCreateKernelSessionRequest,
    ApiSaveKernelRequest,
)
from kagglesdk.kaggle_http_client import KaggleHttpClient


def main():
    ipynb = sys.argv[1]
    slug = sys.argv[2]
    title = slug.split("/")[-1]
    for i, a in enumerate(sys.argv):
        if a == "--title" and i + 1 < len(sys.argv):
            title = sys.argv[i + 1]
    text = open(ipynb, encoding="utf-8").read()

    with KaggleHttpClient() as client:
        from kagglesdk.kernels.services.kernels_api_service import KernelsApiClient
        api = KernelsApiClient(client)
        req = ApiSaveKernelRequest()
        req.slug = slug
        req.new_title = title
        req.language = "python"
        req.kernel_type = "notebook"
        req.is_private = False
        req.enable_internet = True
        req.competition_data_sources = ["google-verifiable-quantum-circuit-compilation"]
        req.session_timeout_seconds = 3600
        req.text = text
        print("save_kernel ...", flush=True)
        try:
            resp = api.save_kernel(req)
            print("  saved:", resp, flush=True)
        except Exception as e:
            body = getattr(getattr(e, "response", None), "text", "")
            print("  ERROR:", str(e)[:300], "|", body[:1500], flush=True)
            raise

    if "--run" in sys.argv:
        with KaggleHttpClient() as client:
            from kagglesdk.kernels.services.kernels_api_service import KernelsApiClient
            api = KernelsApiClient(client)
            sreq = ApiCreateKernelSessionRequest()
            sreq.slug = slug
            sreq.kernel_type = "notebook"
            sreq.language = "python"
            sreq.enable_internet = True
            print("create_kernel_session ...", flush=True)
            try:
                op = api.create_kernel_session(sreq)
                print("  session:", op, flush=True)
            except Exception as e:
                body = getattr(getattr(e, "response", None), "text", "")
                print("  ERROR:", str(e)[:300], "|", body[:800], flush=True)
                raise


if __name__ == "__main__":
    main()
