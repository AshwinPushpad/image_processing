# {
#     "serialNumber": "DS-8664NXI-I8/S-1620250224CCRRFW2051394WCVU",
#     "deviceManufacturer": "hikvision",
#     "deviceTypeModel": "NVR",
#     "firmwareVersion": "V5.04.020",
#     "hardwareVersion": "B-R-K22B1_K22B1-00",
#     "deviceName": "TILABONI",
#     "deviceModel": "DS-8664NXI-I8/S",
#     "macAddress": "bc:29:78:81:42:8c",
#     "manufactureDate": "2024-11-07T00:00:00Z",
#     "additionalInfo": {
#         "encoderVersion": "V5.0",
#         "telecontrolID": "1",
#         "firmwareReleasedDate": "build 241107",
#         "encoderReleasedDate": "build 241101",
#         "deviceID": "48465732-3035-3133-3934-bc297881428c",
#         "version": "2.0",
#         "manufacturer": ""
#     }
# }

import httpx
from pprint import pprint

BASE_URL = "http://dev.jms.logiscan.ai/streams/api/v1/streams"
# BASE_URL = "http://localhost:8000/api/v1/streams"
TIMEOUT = 15

httpx_client = httpx.Client(
    timeout=TIMEOUT,
    limits=httpx.Limits(max_connections=10, max_keepalive_connections=5),
)


def get_all_streams():
    resp = httpx_client.get(f"{BASE_URL}/")
    pprint(resp.json())
    print("#"*80)
    return resp.json()


def delete_stream(stream_id):
    resp = httpx_client.delete(f"{BASE_URL}/{stream_id}")
    pprint(vars(resp))


def register_4_broadcast(stream_id):
    resp = httpx_client.post(f"{BASE_URL}/broadcast/{stream_id}")
    pprint(vars(resp))

def delete_duplicates():
    res = get_all_streams()
    streams = res["items"]
    for stream in streams:
        stream_id = stream["stream_id"]
        print("+" * 10, stream_id)
        if stream["broadcaster_registered"]:
            print(f"deleting {stream_id}")
            delete_stream(stream_id)
            print(f"deleted {stream_id}")
        else:
            print(f"broadcasting {stream_id}")
            register_4_broadcast(stream_id)
            print(f"broadcasted {stream_id}")


if __name__ == "__main__":
    delete_duplicates()
