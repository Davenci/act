"""Local length-prefixed Arena TCP and ACT request/reply protocols."""
import json
import socket
import struct

import numpy as np
import zmq


class ArenaConnection:
    """与 forklift_arena EvaluationSession 的长度前缀 JSON + 二进制数组协议。"""

    def __init__(self, port: int):
        self.connection = socket.create_connection(("127.0.0.1", port), timeout=180)
        self.read_stream = self.connection.makefile("rb")

    def exchange(self, operation: str, **fields):
        request = json.dumps({"operation": operation, **fields}, allow_nan=False, separators=(",", ":")).encode()
        self.connection.sendall(struct.pack("!I", len(request)) + request)
        prefix = self.read_stream.read(4)
        if len(prefix) != 4:
            raise EOFError(f"Arena 在 {operation} 时关闭了连接")
        (size,) = struct.unpack("!I", prefix)
        if not 0 < size <= 32 * 1024**2:
            raise ValueError(f"Arena 响应头长度无效：{size}")
        payload = json.loads(self.read_stream.read(size))
        if "error" in payload:
            raise RuntimeError(f"Arena {operation} 失败：{payload['error']}")
        for row in payload.get("rows", []):
            cameras = {}
            for name, (dtype, shape) in row["cameras"].items():
                array = np.empty(shape, dtype=np.dtype(dtype))
                if self.read_stream.readinto(memoryview(array).cast("B")) != array.nbytes:
                    raise EOFError(f"Arena 相机 {name} 数据不完整")
                cameras[name] = array
            row["cameras"] = cameras
        return payload

    def close(self):
        try:
            self.read_stream.close()
        finally:
            self.connection.close()


class ModelClient:
    def __init__(self, host, port, timeout_ms=5000):
        self.context = zmq.Context()
        self.socket = self.context.socket(zmq.REQ)
        self.socket.setsockopt(zmq.RCVTIMEO, timeout_ms)
        self.socket.setsockopt(zmq.SNDTIMEO, timeout_ms)
        self.socket.setsockopt(zmq.LINGER, 0)
        self.socket.connect(f'tcp://{host}:{port}')
        self.request_id = 0

    def exchange(self, header, *payload):
        self.request_id += 1
        request = dict(header, request_id=self.request_id)
        self.socket.send_multipart([json.dumps(request).encode(), *payload])
        raw, data = self.socket.recv_multipart()
        reply = json.loads(raw)
        if reply['request_id'] != self.request_id:
            raise ValueError('Mismatched ACT request ID')
        if not reply['ok']:
            raise RuntimeError(reply['error'])
        return reply, data

    def info(self):
        reply, _ = self.exchange({'cmd': 'info'})
        return reply

    def infer(self, image):
        if image.dtype != np.uint8 or image.shape != (480, 640, 3):
            raise ValueError('Expected one 480x640 RGB24 frame')
        header = dict(cmd='infer', shape=[1, *image.shape], dtype='uint8')
        reply, data = self.exchange(header, image.tobytes())
        if reply['shape'] != [1, 16, 7] or reply['dtype'] != 'float32':
            raise ValueError('Expected a 1x16x7 float32 ACT trajectory')
        prediction = np.frombuffer(data, dtype=np.float32).reshape(16, 7)
        if not np.isfinite(prediction).all():
            raise ValueError('Non-finite ACT prediction')
        return prediction, float(reply['inference_ms'])

    def close(self):
        self.socket.close()
        self.context.term()
