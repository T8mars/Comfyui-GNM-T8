"""Small streaming GLB writer for morph targets and embedded Body textures."""
from contextlib import contextmanager
import json
from pathlib import Path
import struct

import numpy as np

from .takes import atomic


class _BinaryScene:
    def __init__(self, stream, name, reserve):
        self.stream = stream
        self.reserve = reserve
        self.start = 28 + reserve
        self.stream.seek(self.start)
        self.views = []
        self.accessors = []
        self.mesh = dict(name=name, primitives=[])
        self.doc = dict(asset=dict(version='2.0', generator='GNM Studio'),
                        scene=0, scenes=[dict(nodes=[0])],
                        nodes=[dict(mesh=0, name=name)], meshes=[self.mesh],
                        bufferViews=self.views, accessors=self.accessors)

    def _view(self, size, target=None):
        offset = self.stream.tell() - self.start
        if self.start + offset + size >= 2 ** 32:
            raise ValueError('GLB 文件超过 4 GiB，请分段导出或缩小纹理')
        view = dict(buffer=0, byteOffset=offset, byteLength=size)
        if target is not None:
            view['target'] = target
        self.views.append(view)
        return len(self.views) - 1

    def image(self, png):
        view = self._view(len(png))
        self.stream.write(png)
        self.stream.write(b'\x00' * (-len(png) % 4))
        self.doc.update(images=[dict(bufferView=view, mimeType='image/png')],
                        textures=[dict(source=0, sampler=0)],
                        samplers=[dict(wrapS=33071, wrapT=33071)])

    def write(self, data, kind='VEC3', target=34962):
        a = np.ascontiguousarray(data)
        expected = {'SCALAR': (), 'VEC2': (2,), 'VEC3': (3,)}[kind]
        if (a.dtype.str not in ('<f4', '<u4') or not a.size or a.shape[1:] != expected
                or not np.isfinite(a).all()):
            raise ValueError('GLB 缓冲区形状、类型或数值无效')
        item = dict(bufferView=self._view(a.nbytes, target),
                    componentType=5125 if a.dtype.kind == 'u' else 5126,
                    type=kind, count=len(a))
        if a.dtype.kind == 'f':
            # Min/max across strided triplets is costly for thousands of morphs.
            # Bound the temporary to one attribute and reduce contiguous rows.
            columns = np.ascontiguousarray(a.reshape(len(a), -1).T)
            item.update(min=columns.min(1).tolist(), max=columns.max(1).tolist())
        self.stream.write(memoryview(a).cast('B'))
        self.accessors.append(item)
        return len(self.accessors) - 1

    def weights(self, n, *, sparse=None):
        # Row zero selects the basis mesh. Following rows enable one target each.
        if (sparse is None and n >= 512) or sparse is True:
            # glTF sparse accessors are implicitly zero outside the listed
            # elements. The active coefficient of row i is i*(n-1)+(i-1).
            # Keep the regular time sampler and all n*(n-1) logical samples.
            indices = np.arange(1, n, dtype='<u4') * n - 1
            values = np.ones(n-1, dtype='<f4')
            ix = self._view(indices.nbytes)
            self.stream.write(indices)
            val = self._view(values.nbytes)
            self.stream.write(values)
            sparse = dict(count=n-1, indices=dict(bufferView=ix, componentType=5125),
                          values=dict(bufferView=val))
            self.accessors.append(dict(componentType=5126, type='SCALAR', count=n*(n-1),
                                       min=[0.], max=[1.], sparse=sparse))
            return len(self.accessors)-1
        # Small clips retain the familiar dense representation.
        row = np.zeros(n - 1, '<f4')
        view = self._view(n * row.nbytes)
        self.stream.write(row)
        for i in range(n - 1):
            row[i] = 1
            self.stream.write(row)
            row[i] = 0
        self.accessors.append(dict(bufferView=view, componentType=5126, type='SCALAR',
                                   count=n*(n-1), min=[0.], max=[1.]))
        return len(self.accessors) - 1

    def finish(self):
        size = self.stream.tell() - self.start
        self.doc['buffers'] = [dict(byteLength=size)]
        meta = json.dumps(self.doc, separators=(',', ':'), allow_nan=False).encode('utf8')
        if not (0 < size < 2**32 - self.start and size % 4 == 0 and len(meta) <= self.reserve):
            raise ValueError('GLB 索引或容量超限，请缩短片段')
        # The header and its normal JSON whitespace padding are written last. This
        # avoids a second complete copy of a multi-gigabyte binary payload on disk.
        self.stream.seek(0)
        self.stream.write(struct.pack('<4sIII4s', b'glTF', 2, self.start + size,
                                      self.reserve, b'JSON'))
        self.stream.write(meta.ljust(self.reserve, b' '))
        self.stream.write(struct.pack('<I4s', size, b'BIN\0'))


@contextmanager
def binary_scene(path, name, *, frames=0):
    """Publish one fully written scene, deleting the temporary file on failure."""
    if Path(path).suffix.lower() != '.glb':
        raise ValueError('文件扩展名必须是 .glb')
    with atomic(path) as tmp, tmp.open('wb') as stream:
        scene = _BinaryScene(stream, name, 4096 + 1024 * frames)
        yield scene
        scene.finish()
