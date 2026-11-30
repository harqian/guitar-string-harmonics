"""read audio out of an audacity 3.x .aup3 project without audacity

.aup3 is sqlite. table project holds the project tree in audacity's binary serialization
(dict blob then doc blob, see ProjectSerializer.cpp in audacity 3.7.3), table sampleblocks holds float32 samples.
"""
import sqlite3
import struct
import numpy as np

FT_CharSize, FT_StartTag, FT_EndTag, FT_String, FT_Int, FT_Bool, FT_Long, FT_LongLong, FT_SizeT, FT_Float, FT_Double, FT_Data, FT_Raw, FT_Push, FT_Pop, FT_Name = range(16)


def decode_tree(blob):
    position = 0
    names = {}
    names_stack = []
    char_size = 1
    root = {"tag": "__root__", "attrs": {}, "children": []}
    stack = [root]

    def read(count):
        nonlocal position
        data = blob[position:position + count]
        position += count
        return data

    def text(length):
        data = read(length)
        if char_size == 1:
            return data.decode("utf-8", errors="replace")
        if char_size == 2:
            return data.decode("utf-16-le", errors="replace")
        return data.decode("utf-32-le", errors="replace")

    while position < len(blob):
        kind = blob[position]
        position += 1
        if kind == FT_CharSize:
            char_size = read(1)[0]
        elif kind == FT_Push:
            names_stack.append(names)
            names = {}
        elif kind == FT_Pop:
            names = names_stack.pop()
        elif kind == FT_Name:
            identifier, length = struct.unpack("<HH", read(4))
            names[identifier] = text(length)
        elif kind == FT_StartTag:
            (identifier,) = struct.unpack("<H", read(2))
            node = {"tag": names[identifier], "attrs": {}, "children": []}
            stack[-1]["children"].append(node)
            stack.append(node)
        elif kind == FT_EndTag:
            read(2)
            stack.pop()
        elif kind == FT_String:
            identifier, length = struct.unpack("<Hi", read(6))
            stack[-1]["attrs"][names[identifier]] = text(length)
        elif kind == FT_Float:
            identifier, value, _ = struct.unpack("<HfI", read(10))
            stack[-1]["attrs"][names[identifier]] = value
        elif kind == FT_Double:
            identifier, value, _ = struct.unpack("<HdI", read(14))
            stack[-1]["attrs"][names[identifier]] = value
        elif kind in (FT_Int, FT_Long):
            identifier, value = struct.unpack("<Hi", read(6))
            stack[-1]["attrs"][names[identifier]] = value
        elif kind == FT_Bool:
            identifier, value = struct.unpack("<HB", read(3))
            stack[-1]["attrs"][names[identifier]] = bool(value)
        elif kind == FT_LongLong:
            identifier, value = struct.unpack("<Hq", read(10))
            stack[-1]["attrs"][names[identifier]] = value
        elif kind == FT_SizeT:
            identifier, value = struct.unpack("<HI", read(6))
            stack[-1]["attrs"][names[identifier]] = value
        elif kind in (FT_Data, FT_Raw):
            (length,) = struct.unpack("<i", read(4))
            read(length)
        else:
            raise ValueError(f"unknown serialization type {kind} at {position}")
    return root


def walk(node, tag):
    if node["tag"] == tag:
        yield node
    for child in node["children"]:
        yield from walk(child, tag)


def load_tracks(path):
    database = sqlite3.connect(path)
    autosave_rows = database.execute("select dict, doc from autosave").fetchall()
    project_rows = database.execute("select dict, doc from project").fetchall()
    row = autosave_rows[0] if autosave_rows else project_rows[0]
    source = "autosave" if autosave_rows else "project"
    tree = decode_tree(row[0] + row[1])
    blocks = {}
    for block_id, sample_format, samples in database.execute("select blockid, sampleformat, samples from sampleblocks"):
        blocks[block_id] = (sample_format, samples)
    tracks = []
    for track in walk(tree, "wavetrack"):
        clips = []
        for clip in walk(track, "waveclip"):
            sequence = next(walk(clip, "sequence"))
            pieces = []
            for waveblock in walk(sequence, "waveblock"):
                start = waveblock["attrs"]["start"]
                sample_format, raw = blocks[waveblock["attrs"]["blockid"]]
                if sample_format == 262159:
                    values = np.frombuffer(raw, dtype="<f4")
                elif sample_format == 131073:
                    values = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
                else:
                    raise ValueError(f"unsupported sample format {sample_format}")
                pieces.append((start, values[:waveblock["attrs"]["length"]]))
            pieces.sort(key=lambda piece: piece[0])
            samples = np.concatenate([values for _, values in pieces]) if pieces else np.zeros(0, np.float32)
            assert len(samples) == sequence["attrs"]["numsamples"], (len(samples), sequence["attrs"]["numsamples"])
            clips.append({"attrs": clip["attrs"], "samples": samples})
        tracks.append({"attrs": track["attrs"], "clips": clips})
    return source, tracks


def track_signal(track):
    """one mono float array for the track on the project timeline, starting at time 0"""
    rate = int(round(float(track["attrs"]["rate"])))
    for clip in track["clips"]:
        if float(clip["attrs"].get("centShift", 0)) != 0:
            raise ValueError("pitch shifted clip")
    pieces = []
    end = 0
    for clip in track["clips"]:
        offset = int(round(float(clip["attrs"]["offset"]) * rate))
        trim_left = int(round(float(clip["attrs"].get("trimLeft", 0)) * rate))
        trim_right = int(round(float(clip["attrs"].get("trimRight", 0)) * rate))
        samples = clip["samples"][trim_left:len(clip["samples"]) - trim_right or None]
        pieces.append((offset, samples))
        end = max(end, offset + len(samples))
    signal = np.zeros(end, np.float32)
    for offset, samples in pieces:
        signal[offset:offset + len(samples)] = samples
    return rate, signal
