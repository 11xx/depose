



def measured(free, *, index=0):
    return {"device_selector": str(index), "device_index": index, "device_uuid": "GPU-example",
            "free_mb": free, "total_mb": 10240, "reason": None}
