# -*- coding: utf-8 -*-
"""扁平 32bit 字节地址空间（小端）内存模型。

未初始化字节读出为 0x00；T tile 为连续 64B（8x8 E4M3 行主序），
C tile 为连续 256B（8x8 FP32 行主序，v0.1 无 C 访存指令，仅文档化）。
"""
from .errors import MemoryAccessError

ADDR_SPACE = 1 << 32
TILE_BYTES = 64
C_TILE_BYTES = 256


class Memory:
    def __init__(self):
        self._data = {}

    def _check(self, addr, n):
        addr = int(addr)
        n = int(n)
        if addr < 0 or n < 0 or addr + n > ADDR_SPACE:
            raise MemoryAccessError(
                f"memory access out of range: addr=0x{addr:x} len={n}")
        return addr

    def read(self, addr, n):
        """读 n 字节（未初始化字节为 0）。"""
        addr = self._check(addr, n)
        return bytes(self._data.get(addr + i, 0) for i in range(n))

    def write(self, addr, data):
        """写 data（bytes-like）。"""
        data = bytes(data)
        addr = self._check(addr, len(data))
        for i, b in enumerate(data):
            self._data[addr + i] = b & 0xFF

    def read_hex(self, addr, n):
        return self.read(addr, n).hex()

    def write_hex(self, addr, hexstr):
        """写 hex 字节串（允许空白/冒号/逗号分隔）。"""
        if not isinstance(hexstr, str):
            raise MemoryAccessError("memory hex entry must be a string")
        cleaned = hexstr.replace(" ", "").replace(":", "").replace(",", "").replace("\n", "")
        if len(cleaned) % 2 != 0:
            raise MemoryAccessError(f"odd-length hex string at 0x{int(addr):x}")
        try:
            data = bytes.fromhex(cleaned)
        except ValueError as e:
            raise MemoryAccessError(f"bad hex string at 0x{int(addr):x}: {e}") from e
        self.write(addr, data)

    def dump(self, addr, n):
        """返回 {地址: hex} 形式的区间快照。"""
        addr = self._check(addr, n)
        return {addr: self.read_hex(addr, n)}
