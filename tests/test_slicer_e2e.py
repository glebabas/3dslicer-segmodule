"""Headless 3D Slicer 5.12.4 end-to-end verification script for KoleniSAM2 + sam2_server + MONAI Label."""

from email.parser import BytesParser
from email.policy import default as email_default_policy
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import inspect
import json
import os
from pathlib import Path
import shutil
import socket
import sys
import tempfile
import threading
import traceback
import urllib.parse

import numpy as np
import SimpleITK as sitk
import sitkUtils
import slicer


def _resolve_plugin_dir() -> Path:
    candidates = []
    file_val = globals().get("__file__")
    if file_val:
        candidates.append(Path(file_val).resolve().parent)
    try:
        frame_file = inspect.getfile(inspect.currentframe())
        if frame_file and not frame_file.startswith("<"):
            candidates.append(Path(frame_file).resolve().parent)
    except Exception:
        pass
    try:
        mod = getattr(slicer.modules, "kolenisam2", None)
        if mod is not None and getattr(mod, "path", None):
            candidates.append(Path(mod.path).resolve().parents[1])
    except Exception:
        pass
    candidates.append(Path(r"c:\Users\gleb1\Antigravity projects\koleni\lab_experiments\slicer_plugin"))

    for cand in candidates:
        if (cand / "slicer_module" / "KoleniSAM2.py").is_file():
            return cand
    raise RuntimeError(f"Could not locate slicer_plugin directory from candidates: {candidates}")


PLUGIN_DIR = _resolve_plugin_dir()
MODULE_DIR = PLUGIN_DIR / "slicer_module"
if str(MODULE_DIR) not in sys.path:
    sys.path.insert(0, str(MODULE_DIR))

from KoleniSAM2 import KoleniSAM2Logic, KoleniSAM2Widget, MonaiLabelClient  # noqa: E402


LOG_FILE = PLUGIN_DIR / "e2e_test_result.txt"
SCAN_162_PATH = r"C:\Users\gleb1\db\162 anonym.nii.gz"
SCAN_10_PATH = r"C:\Users\gleb1\db\10 anonym.nii.gz"
LABEL_162_PATH = r"C:\Users\gleb1\db\labels\final\162 anonym.nii.gz"
SAM2_URL = "http://127.0.0.1:8001"

lines = []


def log(msg: str) -> None:
    print(msg, flush=True)
    lines.append(msg)
    LOG_FILE.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _parse_multipart(content_type: str, body: bytes) -> tuple[dict[str, str], dict[str, tuple[str, bytes]]]:
    raw = f"Content-Type: {content_type}\r\nMIME-Version: 1.0\r\n\r\n".encode("utf-8") + body
    msg = BytesParser(policy=email_default_policy).parsebytes(raw)
    fields: dict[str, str] = {}
    files: dict[str, tuple[str, bytes]] = {}
    for part in msg.iter_parts():
        name = part.get_param("name", header="Content-Disposition")
        filename = part.get_filename()
        payload = part.get_payload(decode=True) or b""
        if not name:
            continue
        if filename is not None:
            files[name] = (filename, payload)
        else:
            fields[name] = payload.decode("utf-8", errors="replace")
    return fields, files


def _unused_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


class _MockMonaiState:
    def __init__(self, samples: list[dict], images: dict[str, str], labels: dict[tuple[str, str], str]):
        self.lock = threading.Lock()
        self.queue = list(samples)
        self.images = dict(images)  # image_id -> file_path
        self.labels = dict(labels)  # (image_id, tag) -> file_path
        self.uploaded_labels: list[dict] = []
        self.put_request_paths: list[str] = []


def _make_mock_monai_handler(state: _MockMonaiState, upload_dir: str):
    class MockMonaiHandler(BaseHTTPRequestHandler):
        def log_message(self, format, *args):  # noqa: A002
            pass

        def _send_json(self, code: int, data: dict):
            raw = json.dumps(data).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def _send_file(self, path: str, send_body: bool):
            with open(path, "rb") as fh:
                data = fh.read()
            self.send_response(200)
            self.send_header("Content-Type", "application/octet-stream")
            self.send_header("Content-Disposition", f'attachment; filename="{os.path.basename(path)}"')
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            if send_body:
                self.wfile.write(data)

        def do_HEAD(self):
            parsed = urllib.parse.urlparse(self.path)
            qs = urllib.parse.parse_qs(parsed.query)
            if parsed.path == "/datastore/image":
                img_id = (qs.get("image") or [""])[0]
                with state.lock:
                    exists = img_id in state.images and os.path.isfile(state.images[img_id])
                self.send_response(200 if exists else 404)
                self.end_headers()
                return
            if parsed.path == "/datastore/label":
                img_id = (qs.get("image") or [""])[0]
                tag = (qs.get("tag") or ["final"])[0]
                with state.lock:
                    exists = (img_id, tag) in state.labels and os.path.isfile(state.labels[(img_id, tag)])
                self.send_response(200 if exists else 404)
                self.end_headers()
                return
            self.send_response(404)
            self.end_headers()

        def do_GET(self):
            parsed = urllib.parse.urlparse(self.path)
            qs = urllib.parse.parse_qs(parsed.query)
            if parsed.path == "/info/":
                with state.lock:
                    final_cnt = sum(1 for (_, t) in state.labels if t == "final")
                    orig_cnt = sum(1 for (_, t) in state.labels if t == "original")
                    total = len(state.images)
                self._send_json(
                    200,
                    {
                        "strategies": {
                            "first": {"description": "Get First Sample"},
                            "random": {"description": "Random Sample"},
                        },
                        "labels": ["background", "ST", "GT"],
                        "datastore": {
                            "total": total,
                            "completed": final_cnt,
                            "label_tags": {"final": final_cnt, "original": orig_cnt},
                        },
                    },
                )
                return
            if parsed.path == "/datastore/image":
                img_id = (qs.get("image") or [""])[0]
                with state.lock:
                    path = state.images.get(img_id)
                if not path or not os.path.isfile(path):
                    self._send_json(500 if img_id == "http_500_scan" else 404, {"detail": "Image not found"})
                    return
                self._send_file(path, send_body=True)
                return
            if parsed.path == "/datastore/label":
                img_id = (qs.get("label") or qs.get("image") or [""])[0]
                tag = (qs.get("tag") or ["final"])[0]
                with state.lock:
                    path = state.labels.get((img_id, tag))
                if not path or not os.path.isfile(path):
                    self._send_json(404, {"detail": "Label not found"})
                    return
                self._send_file(path, send_body=True)
                return
            self._send_json(404, {"detail": "Not found"})

        def do_POST(self):
            parsed = urllib.parse.urlparse(self.path)
            length = int(self.headers.get("Content-Length", "0") or 0)
            _ = self.rfile.read(length) if length > 0 else b""
            if parsed.path.startswith("/activelearning/"):
                with state.lock:
                    sample = state.queue.pop(0) if state.queue else {}
                self._send_json(200, sample)
                return
            self._send_json(404, {"detail": "Not found"})

        def do_PUT(self):
            with state.lock:
                state.put_request_paths.append(self.path)
            parsed = urllib.parse.urlparse(self.path)
            qs = urllib.parse.parse_qs(parsed.query)
            length = int(self.headers.get("Content-Length", "0") or 0)
            body = self.rfile.read(length) if length > 0 else b""
            ctype = self.headers.get("Content-Type", "")
            fields, files = _parse_multipart(ctype, body)

            if parsed.path == "/datastore/image":
                img_id = (qs.get("image") or [""])[0]
                if "file" not in files:
                    self._send_json(400, {"detail": "Missing file"})
                    return
                fname, fbytes = files["file"]
                safe_id = "".join(c if c.isalnum() or c in "-_." else "_" for c in img_id)
                out_path = os.path.join(upload_dir, f"img_{safe_id}_{os.path.basename(fname)}")
                with open(out_path, "wb") as fh:
                    fh.write(fbytes)
                with state.lock:
                    state.images[img_id] = out_path
                self._send_json(200, {"image": img_id})
                return

            if parsed.path == "/datastore/label":
                img_id = (qs.get("image") or [""])[0]
                tag = (qs.get("tag") or ["final"])[0]
                if "label" not in files:
                    self._send_json(400, {"detail": "Missing label"})
                    return
                fname, fbytes = files["label"]
                safe_id = "".join(c if c.isalnum() or c in "-_." else "_" for c in img_id)
                out_path = os.path.join(upload_dir, f"lbl_{safe_id}_{tag}_{os.path.basename(fname)}")
                with open(out_path, "wb") as fh:
                    fh.write(fbytes)
                params_obj = json.loads(fields.get("params", "{}") or "{}")
                with state.lock:
                    state.labels[(img_id, tag)] = out_path
                    state.uploaded_labels.append(
                        {"image": img_id, "tag": tag, "path": out_path, "params": params_obj, "bytes": len(fbytes)}
                    )
                self._send_json(200, {"image": img_id, "label": img_id})
                return

            self._send_json(404, {"detail": "Not found"})

    return MockMonaiHandler


def test_r1_volume_selector_and_scene_lifecycle() -> None:
    log("=== [Test 1 / R1] Volume selector, labelmap exclusion, switching, scene close ===")
    slicer.mrmlScene.Clear(0)
    slicer.app.processEvents()

    w = KoleniSAM2Widget()
    w.setup()
    try:
        assert w.volumeSelector.mrmlScene() == slicer.mrmlScene
        assert not w.volumeSelector.showChildNodeTypes
        assert w.volumeSelector.currentNode() is None

        vol1 = slicer.util.loadVolume(SCAN_162_PATH)
        slicer.app.processEvents()
        assert w.volumeSelector.currentNode() == vol1, "volumeSelector failed to auto-select vol1"
        seg1 = w.segSelector.currentNode()
        assert seg1 is not None and seg1.GetClassName() == "vtkMRMLSegmentationNode"
        assert seg1.GetSegmentation().GetSegmentIdBySegmentName("ST")
        assert seg1.GetSegmentation().GetSegmentIdBySegmentName("GT")

        # Labelmap must NOT appear in volumeSelector or replace active scalar volume
        lbl1 = slicer.util.loadLabelVolume(LABEL_162_PATH)
        slicer.app.processEvents()
        assert lbl1.GetClassName() == "vtkMRMLLabelMapVolumeNode"
        assert w.volumeSelector.currentNode() == vol1
        assert w.volumeSelector.nodeCount() == 1, f"Expected 1 scalar node, got {w.volumeSelector.nodeCount()}"

        # Second scalar volume + manual switching + markedSlices clearing + per-volume segmentation
        vol2 = slicer.util.loadVolume(SCAN_10_PATH)
        slicer.app.processEvents()
        assert w.volumeSelector.nodeCount() == 2, f"Expected 2 scalar nodes, got {w.volumeSelector.nodeCount()}"

        w.volumeSelector.setCurrentNode(vol1)
        slicer.app.processEvents()
        w.markedSlices.add(7)
        assert w.segSelector.currentNode() == seg1

        w.volumeSelector.setCurrentNode(vol2)
        slicer.app.processEvents()
        assert w.volumeSelector.currentNode() == vol2
        assert len(w.markedSlices) == 0, "markedSlices must clear on volume switch"
        seg2 = w.segSelector.currentNode()
        assert seg2 is not None and seg2.GetID() != seg1.GetID(), "Each volume must bind its own segmentation"
        assert seg2.GetSegmentation().GetSegmentIdBySegmentName("ST")
        assert seg2.GetSegmentation().GetSegmentIdBySegmentName("GT")
        assert w.segmentEditorWidget.sourceVolumeNode() == vol2
        assert w.segmentEditorWidget.segmentationNode() == seg2

        w.volumeSelector.setCurrentNode(vol1)
        slicer.app.processEvents()
        assert w.segSelector.currentNode() == seg1, "Switching back must restore vol1's segmentation"

        # Scene Clear(0) must reset state and NOT re-create nodes during close
        w._currentMonaiSample = {"volNodeId": vol1.GetID(), "sample": {"id": "dummy"}}
        w._lastUndo = ("a", "b", "c", np.zeros((1,), dtype=np.uint8), np.zeros((1,), dtype=np.uint8), vol1.GetID())
        w.markedSlices.add(3)

        slicer.mrmlScene.Clear(0)
        slicer.app.processEvents()
        assert w._activeVolumeId is None
        assert len(w.markedSlices) == 0
        assert w._lastUndo is None
        assert w._currentMonaiSample is None
        assert not w.undoBtn.enabled
        assert len(slicer.util.getNodesByClass("vtkMRMLScalarVolumeNode")) == 0
        assert len(slicer.util.getNodesByClass("vtkMRMLSegmentationNode")) == 0
        log("R1 PASS: Auto-select, labelmap exclusion, switching, per-vol seg, and scene Clear(0) verified.")
    finally:
        w.cleanup()


def test_r2_embedded_editor_and_sam2_propagation() -> None:
    log("=== [Test 2 / R2] Embedded Segment Editor + SAM2 propagation + cache + undo ===")
    slicer.mrmlScene.Clear(0)
    slicer.app.processEvents()

    logic = KoleniSAM2Logic()
    ok, health = logic.checkServerHealth(SAM2_URL)
    assert ok, f"SAM2 server health failed on {SAM2_URL}: {health}"
    log(f"1. Server health OK: {health}")

    volNode = slicer.util.loadVolume(SCAN_162_PATH)
    lblNode = slicer.util.loadLabelVolume(LABEL_162_PATH)

    w = KoleniSAM2Widget()
    w.setup()
    w.enter()
    try:
        assert w.segmentEditorWidget is not None
        assert w.volumeSelector.currentNode() == volNode
        segNode = w.segSelector.currentNode()
        assert segNode is not None
        assert w.segmentEditorWidget.sourceVolumeNode() == volNode
        assert w.segmentEditorWidget.segmentationNode() == segNode
        assert w.segmentEditorWidget.effectByName("Paint") is not None, "Paint effect missing in embedded editor"
        assert not w.segmentEditorWidget.sourceVolumeNodeSelectorVisible
        assert not w.segmentEditorWidget.segmentationNodeSelectorVisible

        stId, gtId = logic.ensureTendonSegments(segNode, volNode, "ST", "GT")
        refSeg = slicer.mrmlScene.AddNewNodeByClass("vtkMRMLSegmentationNode", "RefSeg")
        try:
            slicer.modules.segmentations.logic().ImportLabelmapToSegmentationNode(lblNode, refSeg)
            refSegIds = refSeg.GetSegmentation().GetSegmentIDs()
            ref_st = logic.readSegmentArray(refSeg, refSegIds[0], volNode)
            ref_gt = logic.readSegmentArray(refSeg, refSegIds[1], volNode)
        finally:
            slicer.mrmlScene.RemoveNode(refSeg)

        # Simulate doctor painting ONLY 3 slices (4, 15, 26) in embedded Segment Editor
        doc_st = np.zeros_like(ref_st)
        doc_gt = np.zeros_like(ref_gt)
        for z in (4, 15, 26):
            if z < doc_st.shape[0]:
                doc_st[z] = ref_st[z]
                doc_gt[z] = ref_gt[z]

        logic.writeSegmentArray(doc_st, segNode, stId, volNode)
        logic.writeSegmentArray(doc_gt, segNode, gtId, volNode)

        w.onPropagate()

        out_st = logic.readSegmentArray(segNode, stId, volNode)
        out_gt = logic.readSegmentArray(segNode, gtId, volNode)
        log(
            f"Shapes: vol={slicer.util.arrayFromVolume(volNode).shape}, "
            f"ref_st_vox={ref_st.sum()}, doc_st_vox={doc_st.sum()}, out_st_vox={out_st.sum()}"
        )
        log(f"Telemetry after 1st run:\n{w.telemetryLabel.text}")
        dice_st = 2.0 * np.logical_and(out_st, ref_st).sum() / (out_st.sum() + ref_st.sum())
        dice_gt = 2.0 * np.logical_and(out_gt, ref_gt).sum() / (out_gt.sum() + ref_gt.sum())
        log(f"2. E2E Slicer 5.12.4 Widget+Server Propagation: ST_Dice={dice_st:.4f}, GT_Dice={dice_gt:.4f}")
        assert dice_st > 0.85 and dice_gt > 0.80, f"Unexpectedly low Dice: {dice_st}, {dice_gt}"
        assert w.undoBtn.enabled

        # Verify saveStateForUndo() and onUndo() restore pre-propagation 3-slice prompts cleanly
        w.segmentEditorWidget.saveStateForUndo()
        w.onUndo()
        undone_st = logic.readSegmentArray(segNode, stId, volNode)
        undone_gt = logic.readSegmentArray(segNode, gtId, volNode)
        assert np.array_equal(undone_st, doc_st), "onUndo() did not restore ST prompt"
        assert np.array_equal(undone_gt, doc_gt), "onUndo() did not restore GT prompt"
        assert not w.undoBtn.enabled

        # Re-propagate and verify instant <0.15s logit cache re-decode on threshold adjustment
        w.onPropagate()
        w.threshStSpin.setValue(3.25)
        w.onPropagate()
        out_st_cached = logic.readSegmentArray(segNode, stId, volNode)
        out_gt_cached = logic.readSegmentArray(segNode, gtId, volNode)
        dice_st_c = 2.0 * np.logical_and(out_st_cached, ref_st).sum() / (out_st_cached.sum() + ref_st.sum())
        dice_gt_c = 2.0 * np.logical_and(out_gt_cached, ref_gt).sum() / (out_gt_cached.sum() + ref_gt.sum())
        log(f"3. Threshold cache re-decode OK! ST_Dice={dice_st_c:.4f}, GT_Dice={dice_gt_c:.4f}\n{w.telemetryLabel.text}")
        assert "кэша логитов" in w.telemetryLabel.text
        assert dice_st_c > 0.85 and dice_gt_c > 0.80
        log("R2 PASS: Embedded Segment Editor, SAM2 3D propagation, logit cache, and Undo verified.")
    finally:
        w.cleanup()


def test_r3_monai_label_workflow() -> None:
    log("=== [Test 3 / R3] Mock MONAI Label: Next (full + sparse GT-only), Save + SimpleITK check, Offline ===")
    slicer.mrmlScene.Clear(0)
    slicer.app.processEvents()

    tmp_dir = tempfile.mkdtemp(prefix="koleni_mock_monai_")
    server = None
    w = None
    try:
        # Build a sparse GT-only NIfTI label (no ST==1 voxels, only GT==2 voxels)
        ref_lbl_sitk = sitk.ReadImage(LABEL_162_PATH)
        ref_lbl_arr = sitk.GetArrayFromImage(ref_lbl_sitk)
        gt_only_arr = np.where(ref_lbl_arr == 2, 2, 0).astype(ref_lbl_arr.dtype)
        gt_only_sitk = sitk.GetImageFromArray(gt_only_arr)
        gt_only_sitk.CopyInformation(ref_lbl_sitk)
        gt_only_path = os.path.join(tmp_dir, "162_gt_only_orig.nii.gz")
        sitk.WriteImage(gt_only_sitk, gt_only_path)

        state = _MockMonaiState(
            samples=[
                {"id": "sample_162_full", "name": "162 anonym.nii.gz"},
                {"id": "sample_162_gt_only", "name": "162 anonym.nii.gz"},
            ],
            images={
                "sample_162_full": SCAN_162_PATH,
                "sample_162_gt_only": SCAN_162_PATH,
            },
            labels={
                ("sample_162_full", "original"): LABEL_162_PATH,
                ("sample_162_gt_only", "original"): gt_only_path,
            },
        )
        handler_cls = _make_mock_monai_handler(state, tmp_dir)
        server = ThreadingHTTPServer(("127.0.0.1", 0), handler_cls)
        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        mock_url = f"http://127.0.0.1:{port}"

        w = KoleniSAM2Widget()
        w.setup()
        w.monaiUrlEdit.setText(mock_url)
        assert w.onRefreshMonaiInfo(silent=True) is True
        assert "онлайн" in w.monaiStatusLabel.text

        # 3a. Next sample with full ST=1 + GT=2 original label -> verify import -> Save -> verify SimpleITK alignment
        assert w.onMonaiNextSample(confirm=False) is True
        slicer.app.processEvents()
        vol1 = w.volumeSelector.currentNode()
        seg1 = w.segSelector.currentNode()
        assert vol1 is not None and vol1.GetName() == "sample_162_full"
        assert seg1 is not None
        assert w.segmentEditorWidget.sourceVolumeNode() == vol1
        assert w.segmentEditorWidget.segmentationNode() == seg1

        stId, gtId = w.logic.ensureTendonSegments(seg1, vol1, "ST", "GT")
        st_arr = w.logic.readSegmentArray(seg1, stId, vol1)
        gt_arr = w.logic.readSegmentArray(seg1, gtId, vol1)
        assert st_arr.sum() > 0 and gt_arr.sum() > 0

        # Expected ST/GT in vol1 grid
        ref_vol_sitk = sitkUtils.PullVolumeFromSlicer(vol1)
        exp_full_sitk = sitk.Resample(ref_lbl_sitk, ref_vol_sitk, sitk.Transform(), sitk.sitkNearestNeighbor, 0)
        exp_full_arr = sitk.GetArrayFromImage(exp_full_sitk)
        assert np.array_equal(st_arr, (exp_full_arr == 1).astype(np.uint8))
        assert np.array_equal(gt_arr, (exp_full_arr == 2).astype(np.uint8))

        assert w.onMonaiSaveLabel(confirm=True) is True, (
            f"Programmatic save failed: status={w.monaiStatusLabel.text!r}, puts={state.put_request_paths}"
        )
        assert len(state.uploaded_labels) == 1
        up1 = state.uploaded_labels[0]
        assert up1["image"] == "sample_162_full" and up1["tag"] == "final"

        scan_ref_sitk = sitk.ReadImage(SCAN_162_PATH)
        up1_sitk = sitk.ReadImage(up1["path"])
        up1_res = sitk.Resample(up1_sitk, scan_ref_sitk, sitk.Transform(), sitk.sitkNearestNeighbor, 0)
        up1_res_arr = sitk.GetArrayFromImage(up1_res)
        exp_scan_full = sitk.GetArrayFromImage(
            sitk.Resample(ref_lbl_sitk, scan_ref_sitk, sitk.Transform(), sitk.sitkNearestNeighbor, 0)
        )
        assert up1_res.GetSize() == (512, 512, 31)
        assert set(np.unique(up1_res_arr).tolist()) == {0, 1, 2}
        assert np.array_equal(up1_res_arr == 1, exp_scan_full == 1)
        assert np.array_equal(up1_res_arr == 2, exp_scan_full == 2)
        log("3a. MONAI Next + Save (ST=1, GT=2) SimpleITK exact geometry & voxel check PASS.")

        # 3b. Sparse GT-only sample (ST empty, only GT==2) -> must NOT shift GT into ST!
        assert w.onMonaiNextSample(confirm=False) is True
        slicer.app.processEvents()
        vol2 = w.volumeSelector.currentNode()
        seg2 = w.segSelector.currentNode()
        assert vol2 is not None and vol2.GetName() == "sample_162_gt_only"
        stId2, gtId2 = w.logic.ensureTendonSegments(seg2, vol2, "ST", "GT")
        st_arr2 = w.logic.readSegmentArray(seg2, stId2, vol2)
        gt_arr2 = w.logic.readSegmentArray(seg2, gtId2, vol2)
        assert st_arr2.sum() == 0, f"Sparse GT-only shifted into ST! st_sum={st_arr2.sum()}"
        assert gt_arr2.sum() > 0, "Sparse GT-only failed to load GT"

        assert w.onMonaiSaveLabel(confirm=True) is True, (
            f"Programmatic save failed: status={w.monaiStatusLabel.text!r}, puts={state.put_request_paths}"
        )
        assert len(state.uploaded_labels) == 2
        up2 = state.uploaded_labels[1]
        assert up2["image"] == "sample_162_gt_only" and up2["tag"] == "final"
        up2_sitk = sitk.ReadImage(up2["path"])
        up2_res = sitk.Resample(up2_sitk, scan_ref_sitk, sitk.Transform(), sitk.sitkNearestNeighbor, 0)
        up2_res_arr = sitk.GetArrayFromImage(up2_res)
        exp_scan_gt_only = sitk.GetArrayFromImage(
            sitk.Resample(gt_only_sitk, scan_ref_sitk, sitk.Transform(), sitk.sitkNearestNeighbor, 0)
        )
        assert up2_res.GetSize() == (512, 512, 31)
        assert set(np.unique(up2_res_arr).tolist()) == {0, 2}, f"Unexpected labels: {np.unique(up2_res_arr)}"
        assert np.array_equal(up2_res_arr, exp_scan_gt_only)
        log("3b. Sparse GT-only Next + Save (ST=empty, GT=2) SimpleITK exact check PASS.")

        # 3c. Offline MONAI Label must fail gracefully and preserve active scene
        offline_port = _unused_port()
        w.monaiUrlEdit.setText(f"http://127.0.0.1:{offline_port}")
        active_vol_id = vol2.GetID()
        assert w.onMonaiNextSample(confirm=False) is False
        assert "недоступен" in w.monaiStatusLabel.text
        assert w.volumeSelector.currentNode() is not None
        assert w.volumeSelector.currentNode().GetID() == active_vol_id
        assert w.logic.readSegmentArray(seg2, gtId2, vol2).sum() == gt_arr2.sum()
        assert w.onMonaiSaveLabel(confirm=False) is False
        assert "недоступен" in w.monaiStatusLabel.text
        log("3c. Offline MONAI Label graceful error handling & scene preservation PASS.")
    finally:
        if w is not None:
            w.cleanup()
        if server is not None:
            server.shutdown()
            server.server_close()
        shutil.rmtree(tmp_dir, ignore_errors=True)


def test_r3_regression_edge_cases() -> None:
    log("=== [Test 4 / R3 Regressions] RFC 5987, download/corrupt errors, StorageNode preservation, special-char name ===")
    assert (
        MonaiLabelClient._filename_from_headers({"content-disposition": "attachment; filename*=utf-8''162%20anonym.nrrd"})
        == "162 anonym.nrrd"
    )

    slicer.mrmlScene.Clear(0)
    slicer.app.processEvents()

    tmp_dir = tempfile.mkdtemp(prefix="koleni_monai_reg_")
    server = None
    w = None
    try:
        corrupt_path = os.path.join(tmp_dir, "corrupt.nii.gz")
        with open(corrupt_path, "wb") as fh:
            fh.write(b"NOT_A_VALID_NIFTI_FILE")

        state = _MockMonaiState(
            samples=[
                {"id": "http_500_scan", "name": "missing.nii.gz"},
                {"id": "corrupt_scan", "name": "corrupt.nii.gz"},
            ],
            images={"corrupt_scan": corrupt_path},
            labels={},
        )
        handler_cls = _make_mock_monai_handler(state, tmp_dir)
        server = ThreadingHTTPServer(("127.0.0.1", 0), handler_cls)
        port = server.server_address[1]
        threading.Thread(target=server.serve_forever, daemon=True).start()
        mock_url = f"http://127.0.0.1:{port}"

        w = KoleniSAM2Widget()
        w.setup()
        w.monaiUrlEdit.setText(mock_url)

        # Load a file-backed volume manually (not yet in MONAI datastore) and paint 1 slice
        vol_local = slicer.util.loadVolume(SCAN_162_PATH)
        slicer.app.processEvents()
        orig_storage_fn = vol_local.GetStorageNode().GetFileName()
        assert os.path.normpath(orig_storage_fn) == os.path.normpath(SCAN_162_PATH)

        seg_local = w.segSelector.currentNode()
        stId, gtId = w.logic.ensureTendonSegments(seg_local, vol_local, "ST", "GT")
        vol_shape = slicer.util.arrayFromVolume(vol_local).shape
        st_prompt = np.zeros(vol_shape, dtype=np.uint8)
        st_prompt[15, 250:260, 250:260] = 1
        w.logic.writeSegmentArray(st_prompt, seg_local, stId, vol_local)

        # 1. HTTP download failure preserves existing scene
        assert w.onMonaiNextSample(confirm=False) is False
        assert "недоступен" in w.monaiStatusLabel.text
        assert w.volumeSelector.currentNode() == vol_local
        assert w.logic.readSegmentArray(seg_local, stId, vol_local).sum() == 100

        # 2. Corrupt file triggers local processing error (not "недоступен") without crashing
        assert w.onMonaiNextSample(confirm=False) is False
        assert "Ошибка локальной обработки" in w.monaiStatusLabel.text
        assert "недоступен" not in w.monaiStatusLabel.text

        # 3. File-backed volNode not yet in MONAI datastore preserves StorageNode.GetFileName()
        vol_local = slicer.util.loadVolume(SCAN_162_PATH)
        slicer.app.processEvents()
        orig_storage_fn = vol_local.GetStorageNode().GetFileName()
        assert os.path.normpath(orig_storage_fn) == os.path.normpath(SCAN_162_PATH)
        seg_local = w.segSelector.currentNode()
        stId, _ = w.logic.ensureTendonSegments(seg_local, vol_local, "ST", "GT")
        st_prompt = np.zeros(slicer.util.arrayFromVolume(vol_local).shape, dtype=np.uint8)
        st_prompt[15, 250:260, 250:260] = 1
        w.logic.writeSegmentArray(st_prompt, seg_local, stId, vol_local)

        assert w.onMonaiSaveLabel(confirm=True) is True, (
            f"Programmatic save failed: status={w.monaiStatusLabel.text!r}, puts={state.put_request_paths}"
        )
        assert os.path.normpath(vol_local.GetStorageNode().GetFileName()) == os.path.normpath(SCAN_162_PATH)
        assert "162 anonym" in state.images
        assert any(u["image"] == "162 anonym" and u["tag"] == "final" for u in state.uploaded_labels)

        # 4. Programmatic volNode named "1: T2 / sag" uploads cleanly via URL-encoded query params
        slicer.mrmlScene.Clear(0)
        slicer.app.processEvents()
        vol_prog = slicer.mrmlScene.AddNewNodeByClass("vtkMRMLScalarVolumeNode", "1: T2 / sag")
        slicer.util.updateVolumeFromArray(vol_prog, np.zeros((4, 16, 16), dtype=np.int16))
        slicer.app.processEvents()
        assert w.volumeSelector.currentNode() == vol_prog
        seg_prog = w.segSelector.currentNode()
        stId_p, _ = w.logic.ensureTendonSegments(seg_prog, vol_prog, "ST", "GT")
        st_p = np.zeros((4, 16, 16), dtype=np.uint8)
        st_p[1, 4:8, 4:8] = 1
        w.logic.writeSegmentArray(st_p, seg_prog, stId_p, vol_prog)

        assert w.onMonaiSaveLabel(confirm=True) is True, (
            f"Programmatic save failed: status={w.monaiStatusLabel.text!r}, puts={state.put_request_paths}"
        )
        assert "/datastore/image?image=1%3A+T2+%2F+sag" in state.put_request_paths
        assert "/datastore/label?image=1%3A+T2+%2F+sag&tag=final" in state.put_request_paths
        log("R3 Regressions PASS: RFC 5987, HTTP/corrupt errors, StorageNode preservation, and special-char node name verified.")
    finally:
        if w is not None:
            w.cleanup()
        if server is not None:
            server.shutdown()
            server.server_close()
        shutil.rmtree(tmp_dir, ignore_errors=True)


def main() -> int:
    try:
        test_r1_volume_selector_and_scene_lifecycle()
        test_r2_embedded_editor_and_sam2_propagation()
        test_r3_monai_label_workflow()
        test_r3_regression_edge_cases()
        log("ALL_PASS")
        return 0
    except Exception:
        log("FAILED:\n" + traceback.format_exc())
        return 1


exit_code = main()
sys.exit(exit_code)
