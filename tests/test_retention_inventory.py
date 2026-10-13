from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'war'))
from retention_inventory import inventory

from ai_transcribe.domain import EvidenceManifest, IdKind, OpaqueId, Producer, Processing, Status
import pytest


def test_inventory_keeps_cited_and_ambiguous_bundles_without_following_links(tmp_path):
    root = tmp_path / 'bench'
    bundle = root / 'runs' / 'sample'
    bundle.mkdir(parents=True)
    manifest = EvidenceManifest(OpaqueId.mint(IdKind.BUNDLE), OpaqueId.mint(IdKind.JOB), Producer('test', '1'), Status(Processing.SUCCEEDED))
    (bundle / 'manifest.json').write_bytes(manifest.to_bytes())
    (bundle / 'payload').write_bytes(b'raw evidence')
    reference = tmp_path / 'references'
    reference.mkdir()
    (reference / 'todo.md').write_text(str(manifest.id))
    external = tmp_path / 'external'
    external.mkdir()
    (external / 'manifest.json').write_bytes(manifest.to_bytes())
    (root / 'link').symlink_to(external, target_is_directory=True)
    before = (bundle / 'manifest.json').read_bytes()
    result = inventory(root, references=[reference])
    assert len(result['bundles']) == 1
    entry = result['bundles'][0]
    assert entry['proposed'] == 'keep' and entry['reasons'] == ['reference-present']
    assert not result['deletion_authorized'] and not result['reference_scan_complete']
    assert any(h['reason'] == 'non-regular-entry-kept' for h in result['hazards'])
    assert (bundle / 'manifest.json').read_bytes() == before
    assert inventory(root)['bundles'][0]['reasons'] == ['ownership-or-reference-closure-unproven']
    with pytest.raises(ValueError):
        inventory(root / 'link')
