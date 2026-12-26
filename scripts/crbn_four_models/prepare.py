"""Construct the six CRBN/DDB1 networks using only the frozen coordinate inputs."""

import gzip
import json
import sys
from hashlib import sha256
from pathlib import Path

import numpy as np
from Bio.PDB.MMCIF2Dict import MMCIF2Dict

FILES = {
    "6H0F.cif.gz": "2e61935c653dc8bcb9a9ab4ded6405f8f7ce678be684335b2a40cbf6a4da17ec",
    "7U8F.cif.gz": "d8d70ea747276e95b927ff43b2acf7780c99865f9776f52db55b9dd74aa9baea",
    "8CVP.cif.gz": "0ad9633ed90b3ea952392791a295f21b9cb56f747a166f5c9c25ecf99dcef551",
    "8D7X.cif.gz": "53b0c2441ca8a52235d976be1e6e63dca4e962e9deb6e5e028932a597f2dbdb1",
    "8D7Y.cif.gz": "a763388903c4f878e2c500af9a57aad094d8d7ab70c89ab48521e9b07e9aada6",
    "9SVI.cif.gz": "1d98f824fd970b3a116a3f5934188c1297e7b53fcba3f11a06414afbb379775c",
    "reference_ensemble_portable.npz": "2996a0039f7ae671b965e58dce78bbf1891c540415bfd5ea6edc09ffed734f5d",
}
COUNTS = {
    "8CVP": (80, 1135),
    "8D7X": (80, 1135),
    "8D7Y": (80, 1135),
    "6H0F": (105, 826),
    "7U8F": (105, 826),
    "9SVI": (96, 818),
}


def digest(p):
    return sha256(p.read_bytes()).hexdigest()


def columns(obj, section, fields):
    return zip(*(obj[f"_{section}.{f}"] for f in fields.split()), strict=True)


def parse(file, pdb, core, target):
    chains = "AB" if pdb == "7U8F" else "BA"
    cr, dd = chains
    with gzip.open(file, "rt", encoding="utf-8") as stream:
        data = MMCIF2Dict(stream)
    assert data["_entry.id"][0].upper() == pdb
    positions = set()
    refs = list(
        columns(
            data,
            "struct_ref_seq",
            "pdbx_strand_id pdbx_db_accession pdbx_auth_seq_align_beg pdbx_auth_seq_align_end db_align_beg db_align_end",
        )
    )
    for ids, acc, a, b, c, d in refs:
        if cr in ids.split(",") and acc == "Q96SW2":
            assert (a, b) == (c, d) and 1 <= int(a) <= int(b) <= 442
            positions.update(range(int(a), int(b) + 1))
    if pdb == "9SVI":
        assert any(dd in ids.split(",") and acc == "Q16531" for ids, acc, *_ in refs)
        assert data["_pdbx_struct_assembly_gen.oper_expression"] == ["1"]
        assert data["_pdbx_struct_oper_list.type"] == ["identity operation"]
    lookup = {cr: {}, dd: {}}
    fields = (
        "group_PDB label_atom_id pdbx_PDB_model_num pdbx_PDB_ins_code auth_asym_id "
        "auth_seq_id label_entity_id label_asym_id occupancy Cartn_x Cartn_y Cartn_z"
    )
    for kind, atom, model, ins, ch, sid, entity, asym, occ, *xyz in columns(
        data, "atom_site", fields
    ):
        if (
            ch not in chains
            or kind != "ATOM"
            or atom != "CA"
            or model != "1"
            or ins not in (".", "?")
        ):
            continue
        num = int(sid)
        if ch == cr and num not in positions:
            continue
        if pdb == "9SVI":
            if float(occ) <= 0:
                continue
            assert (ch, entity, asym) in [("A", "1", "A"), ("B", "2", "B")] and num not in lookup[
                ch
            ]
        lookup[ch].setdefault(num, list(map(float, xyz)))
    assert set(core) <= lookup[cr].keys()
    extra = sorted(lookup[cr].keys() - set(core))
    partner = sorted(lookup[dd])
    assert (len(extra), len(partner)) == COUNTS[pdb]
    raw = np.array([lookup[cr][r] for r in [*core, *extra]] + [lookup[dd][r] for r in partner])
    center = raw[:269].mean(0)
    dest = target.mean(0)
    left, _, right = np.linalg.svd((raw[:269] - center).T @ (target - dest))
    rot = left @ np.diag([1.0, 1.0, np.sign(np.linalg.det(left @ right))]) @ right
    xyz = (raw - center) @ rot + dest
    assert np.isfinite(xyz).all() and np.linalg.det(rot) > 0.999999
    if pdb != "9SVI":
        np.testing.assert_allclose(xyz[:269], target, atol=1e-6, rtol=1e-5)
    return xyz, extra, partner, chains


def main(src, work):
    if not __debug__:
        raise RuntimeError("Run without -O")
    for name, expected in FILES.items():
        if digest(src / name) != expected:
            raise ValueError("Wrong input: " + name)
    with np.load(src / "reference_ensemble_portable.npz", allow_pickle=False) as ref:
        ensemble = ref["aligned_coordinates_A"]
        core = ref["author_residue_numbers"]
        mask = ref["open_mask"]
        labels = [str(v)[:4] for v in ref["labels"]]
    assert ensemble.shape == (70, 269, 3) and mask.dtype == bool and mask.sum() == 5
    assert set(np.array(labels)[mask]) == set(COUNTS) - {"9SVI"} and "9SVI" not in labels
    axis = (ensemble[mask].mean(0) - ensemble[~mask].mean(0)).ravel()
    axis /= np.linalg.norm(axis)
    out = work / "coordinates"
    out.mkdir(parents=True, exist_ok=False)
    records = {}
    for pdb in COUNTS:
        target = ensemble.mean(0) if pdb == "9SVI" else ensemble[labels.index(pdb)]
        xyz, extra, partner, chains = parse(src / (pdb + ".cif.gz"), pdb, core, target)
        path = out / (pdb + ".npz")
        np.savez(
            path, xyz=xyz, core=core, added=np.asarray(extra), ddb1=np.asarray(partner), axis=axis
        )
        records[pdb] = dict(
            sha256=digest(path),
            n_core=len(core),
            n_extra=len(extra),
            n_ddb1=len(partner),
            chains_CRBN_DDB1=chains,
        )
        print(pdb, len(core), len(extra), len(partner), flush=True)
    (out / "inputs.json").write_text(
        json.dumps(
            dict(raw_inputs=FILES, loader=digest(Path(__file__)), structures=records), indent=2
        ),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
