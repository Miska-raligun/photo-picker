"""Create PhotoPick executable updates. Codec adapted from thr30ii-mcp (MIT)."""
import hashlib, pathlib, re, struct, sys, zlib
LIMIT = 96 * 1024 * 1024

def digest(data):
    return hashlib.sha256(data).hexdigest()

def encode(old, new):
    # Sliding search tolerates shifted sections. Confirm a complete block before COPY.
    if not 0 < len(new) <= LIMIT or len(old) > LIMIT:
        raise ValueError('unexpected image size')
    block = 256
    out = bytearray(b'PPK1')
    def literal(chunk):
        if chunk:
            out.extend(struct.pack('<I',len(chunk)))
            out.extend(chunk)
    if not old:
        literal(new)
    else:
        index = {old[i:i+16]:i for i in range(0,len(old)-block+1,block)}
        i = start = 0
        while i + block <= len(new):
            j = index.get(new[i:i+16])
            if j is None or old[j:j+block] != new[i:i+block]:
                i += 1
                continue
            literal(new[start:i])
            n = block
            while i+n+block <= len(new) and old[j+n:j+n+block] == new[i+n:i+n+block]:
                n += block
            out.extend(struct.pack('<II',n | 0x80000000,j))
            i += n
            start = i
        literal(new[start:])
    return zlib.compress(out, 9)


def restore(old, patch, expected):
    data = zlib.decompressobj().decompress(patch, 2*LIMIT+1)
    if not data.startswith(b'PPK1') or len(data)>2*LIMIT:
        raise ValueError('invalid package')
    pos, result = 4, bytearray()
    while pos < len(data):
        op, = struct.unpack_from('<I', data, pos)
        pos += 4
        count = op & 0x7fffffff
        if not 0 < count <= LIMIT-len(result):
            raise ValueError('invalid length')
        if op >> 31:
            start, = struct.unpack_from('<I', data, pos)
            pos += 4
            chunk = old[start:start+count]
        else:
            chunk = data[pos:pos+count]
            pos += count
        if len(chunk)!=count:
            raise ValueError('truncated data')
        result.extend(chunk)
    if digest(result)!=expected:
        raise ValueError('image digest mismatch')
    return bytes(result)

def publish(folder, previous):
    new = (folder / 'photo-pick' / 'photo-pick-server.exe').read_bytes()
    target = digest(new)
    def save(source, old):
        patch = encode(old,new)
        if restore(old,patch,target)!=new:
            raise ValueError('roundtrip failed')
        print(source, len(patch), flush=True)
        return folder / f'update-windows-x64-{source}-{target}.ppk', patch
    full_path, full = save('full', b'')
    full_path.write_bytes(full)
    for path in previous.glob('update-windows-x64-full-*.ppk'):
        match = re.fullmatch(r'update-windows-x64-full-([a-f0-9]{64})[.]ppk',path.name)
        if not match or match[1]==target:
            continue
        old = restore(b'',path.read_bytes(),match[1])
        delta_path, delta = save(match[1],old)
        if len(delta)<len(full):
            delta_path.write_bytes(delta)

if __name__ == '__main__':
    publish(*map(pathlib.Path,sys.argv[1:]))
