"""3D Slicer 5.x Scripted Loadable Module: KOLENI SAM2.1-Small 3D Tendon Propagator.

Works directly in one Slicer window with embedded Segment Editor and MONAI Label:
1. Click 'Следующий' in the MONAI Label section (port 8000) or load any scan via 'Add Data'.
2. Paint ST and GT on 1-3 slices in the embedded Segment Editor.
3. Press Ctrl+Shift+S or click '▶ Достроить 3D по всему объёму' (port 8001).
4. Inspect & click 'Сохранить' to submit ST (1) + GT (2) to MONAI Label.
"""

import getpass
import http.client
import io
import json
import os
from pathlib import Path
import re
import shutil
import socket
import subprocess
import tempfile
import urllib.error
import urllib.parse
import urllib.request
import uuid

import ctk
import numpy as np
import qt
import slicer
from slicer.ScriptedLoadableModule import (
    ScriptedLoadableModule,
    ScriptedLoadableModuleLogic,
    ScriptedLoadableModuleWidget,
)
from slicer.util import VTKObservationMixin
import vtk


DEFAULT_SERVER_URL = os.environ.get("KOLENI_SAM2_URL", "http://127.0.0.1:8001")
DEFAULT_MONAI_URL = os.environ.get("KOLENI_MONAI_URL", "http://127.0.0.1:8000")
MONAI_START_SCRIPT = os.environ.get("KOLENI_MONAI_START_SCRIPT", "start_labeling.bat")
VENV_PYTHON = os.environ.get("KOLENI_VENV_PYTHON", r"C:\Users\gleb1\monai\venv\Scripts\python.exe")
_REPO_ROOT = Path(__file__).resolve().parents[1]
SERVER_SCRIPT = str(
    (_REPO_ROOT / "server" / "sam2_server.py")
    if (_REPO_ROOT / "server" / "sam2_server.py").exists()
    else (_REPO_ROOT / "sam2_server.py")
)


def _default_client_id() -> str:
    env_id = os.environ.get("KOLENI_CLIENT_ID", "").strip()
    if env_id:
        return env_id
    try:
        raw = f"{socket.gethostname()}-{getpass.getuser()}"
        cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", raw).strip("_")
        return cleaned or "koleni-slicer"
    except Exception:
        return "koleni-slicer"


class MonaiLabelError(RuntimeError):
    """Raised on MONAI Label server communication or protocol errors."""


class MonaiLocalError(RuntimeError):
    """Raised on local Slicer volume/label load or export errors."""


def _sanitize_filename(name: str, fallback: str = "file") -> str:
    """Strip directory components and replace OS-unsafe filename characters."""
    if not name:
        return fallback
    base = re.split(r"[\\/]+", str(name).strip())[-1]
    base = re.sub(r'[<>:"/\\|?*\x00-\x1f]', "_", base).strip(" .")
    if not base or base in (".", ".."):
        return fallback
    return base


def _encode_multipart_formdata(fields: dict, files: list) -> tuple[bytes, str]:
    """Encode fields and binary files into multipart/form-data body using stdlib only."""
    boundary = f"----KoleniBoundary{uuid.uuid4().hex}"
    chunks = []
    for name, value in fields.items():
        chunks.append(f"--{boundary}\r\n".encode("utf-8"))
        chunks.append(f'Content-Disposition: form-data; name="{name}"\r\n\r\n'.encode("utf-8"))
        chunks.append(str(value).encode("utf-8"))
        chunks.append(b"\r\n")

    for field_name, filename, data_bytes, content_type in files:
        safe_name = os.path.basename(filename).replace('"', "_")
        chunks.append(f"--{boundary}\r\n".encode("utf-8"))
        chunks.append(
            f'Content-Disposition: form-data; name="{field_name}"; filename="{safe_name}"\r\n'.encode("utf-8")
        )
        chunks.append(f"Content-Type: {content_type}\r\n\r\n".encode("utf-8"))
        chunks.append(data_bytes)
        chunks.append(b"\r\n")

    chunks.append(f"--{boundary}--\r\n".encode("utf-8"))
    body = b"".join(chunks)
    return body, f"multipart/form-data; boundary={boundary}"


def _strip_nii_ext(filename: str) -> str:
    base = os.path.basename(filename)
    low = base.lower()
    if low.endswith(".nii.gz"):
        return base[:-7]
    if low.endswith(".nii") or low.endswith(".nrrd") or low.endswith(".mha"):
        return os.path.splitext(base)[0]
    return os.path.splitext(base)[0] or base


class MonaiLabelClient:
    """Lightweight stdlib HTTP client for MONAI Label REST API (port 8000)."""

    def __init__(self, server_url: str = DEFAULT_MONAI_URL, timeout: float = 15.0):
        self.server_url = server_url.strip().rstrip("/")
        self.timeout = float(timeout)

    def _request_raw(
        self,
        method: str,
        path_and_query: str,
        body: bytes | None = None,
        headers: dict | None = None,
        timeout: float | None = None,
    ) -> tuple[int, dict, bytes]:
        url = f"{self.server_url}{path_and_query}"
        req = urllib.request.Request(url, data=body, headers=headers or {}, method=method)
        eff_timeout = self.timeout if timeout is None else float(timeout)
        with urllib.request.urlopen(req, timeout=eff_timeout) as resp:
            resp_headers = {k.lower(): v for k, v in resp.headers.items()}
            return int(resp.status), resp_headers, resp.read()

    def info(self, timeout: float = 2.0) -> dict:
        _, _, raw = self._request_raw("GET", "/info/", timeout=timeout)
        return json.loads(raw.decode("utf-8"))

    def next_sample(self, strategy: str = "first", client_id: str = "koleni-slicer") -> dict:
        strat = urllib.parse.quote_plus(strategy or "first")
        payload = json.dumps({"client_id": client_id}).encode("utf-8")
        _, _, raw = self._request_raw(
            "POST",
            f"/activelearning/{strat}",
            body=payload,
            headers={"Content-Type": "application/json"},
        )
        return json.loads(raw.decode("utf-8"))

    def image_exists(self, image_id: str) -> bool:
        q = urllib.parse.urlencode({"image": image_id})
        try:
            status, _, _ = self._request_raw("HEAD", f"/datastore/image?{q}", timeout=5.0)
            return 200 <= status < 300
        except urllib.error.HTTPError as exc:
            if exc.code == 404:
                return False
            raise

    def download_image(self, image_id: str, dest_dir: str, fallback_name: str | None = None) -> str:
        q = urllib.parse.urlencode({"image": image_id})
        _, resp_headers, raw = self._request_raw("GET", f"/datastore/image?{q}", timeout=60.0)
        raw_name = self._filename_from_headers(resp_headers) or fallback_name or f"{image_id}.nii.gz"
        filename = _sanitize_filename(raw_name, fallback="image.nii.gz")
        if not filename.lower().endswith((".nii", ".nii.gz", ".nrrd", ".mha", ".mhd")):
            filename = f"{filename}.nii.gz"
        out_path = os.path.join(dest_dir, filename)
        with open(out_path, "wb") as fh:
            fh.write(raw)
        return out_path

    def upload_image(
        self,
        image_id: str,
        file_path: str,
        params: dict | None = None,
        upload_filename: str | None = None,
    ) -> dict:
        q = urllib.parse.urlencode({"image": image_id})
        with open(file_path, "rb") as fh:
            data_bytes = fh.read()
        remote_name = _sanitize_filename(upload_filename or f"{image_id}.nii.gz", fallback="volume.nii.gz")
        body, content_type = _encode_multipart_formdata(
            fields={"params": json.dumps(params or {})},
            files=[("file", remote_name, data_bytes, "application/octet-stream")],
        )
        _, _, raw = self._request_raw(
            "PUT",
            f"/datastore/image?{q}",
            body=body,
            headers={"Content-Type": content_type, "Content-Length": str(len(body))},
            timeout=60.0,
        )
        return json.loads(raw.decode("utf-8")) if raw else {"image": image_id}

    def label_exists(self, image_id: str, tag: str = "original") -> bool:
        q = urllib.parse.urlencode({"image": image_id, "tag": tag})
        try:
            status, _, _ = self._request_raw("HEAD", f"/datastore/label?{q}", timeout=5.0)
            return 200 <= status < 300
        except urllib.error.HTTPError as exc:
            if exc.code == 404:
                return False
            raise

    def download_label(self, image_id: str, tag: str, dest_dir: str) -> str:
        # Per MONAI Label datastore.py: GET /datastore/label uses query param `label=`
        q = urllib.parse.urlencode({"label": image_id, "tag": tag})
        _, resp_headers, raw = self._request_raw("GET", f"/datastore/label?{q}", timeout=60.0)
        raw_name = self._filename_from_headers(resp_headers) or f"{image_id}_{tag}.nii.gz"
        filename = _sanitize_filename(raw_name, fallback=f"label_{_sanitize_filename(tag, 'orig')}.nii.gz")
        if not filename.lower().endswith((".nii", ".nii.gz", ".nrrd", ".mha", ".mhd")):
            filename = f"{filename}.nii.gz"
        out_path = os.path.join(dest_dir, filename)
        with open(out_path, "wb") as fh:
            fh.write(raw)
        return out_path

    def upload_label(
        self,
        image_id: str,
        file_path: str,
        tag: str = "final",
        params: dict | None = None,
        upload_filename: str | None = None,
    ) -> dict:
        q = urllib.parse.urlencode({"image": image_id, "tag": tag})
        with open(file_path, "rb") as fh:
            data_bytes = fh.read()
        remote_name = _sanitize_filename(upload_filename or f"{image_id}.nii.gz", fallback="label.nii.gz")
        body, content_type = _encode_multipart_formdata(
            fields={"params": json.dumps(params or {})},
            files=[("label", remote_name, data_bytes, "application/octet-stream")],
        )
        _, _, raw = self._request_raw(
            "PUT",
            f"/datastore/label?{q}",
            body=body,
            headers={"Content-Type": content_type, "Content-Length": str(len(body))},
            timeout=60.0,
        )
        return json.loads(raw.decode("utf-8")) if raw else {"image": image_id, "label": image_id}

    @staticmethod
    def _filename_from_headers(headers: dict) -> str | None:
        disp = ""
        for k, v in headers.items():
            if k.lower() == "content-disposition":
                disp = v or ""
                break
        if not disp:
            return None

        # Prefer RFC 5987 filename*=charset'lang'percent-encoded-value
        m_ext = re.search(
            r"""filename\*\s*=\s*(?:"([^"]*)"|([^;]+))""",
            disp,
            flags=re.IGNORECASE,
        )
        if m_ext:
            raw_ext = (m_ext.group(1) if m_ext.group(1) is not None else m_ext.group(2)).strip()
            parts = raw_ext.split("'", 2)
            if len(parts) == 3:
                charset = parts[0].strip() or "utf-8"
                encoded_val = parts[2].strip()
                try:
                    decoded = urllib.parse.unquote(encoded_val, encoding=charset, errors="replace")
                except LookupError:
                    decoded = urllib.parse.unquote(encoded_val, encoding="utf-8", errors="replace")
            else:
                decoded = urllib.parse.unquote(raw_ext, encoding="utf-8", errors="replace")
            sanitized = _sanitize_filename(decoded, fallback="")
            if sanitized:
                return sanitized

        m_std = re.search(
            r"""filename\s*=\s*(?:"([^"]*)"|([^;\s]+))""",
            disp,
            flags=re.IGNORECASE,
        )
        if m_std:
            raw_std = m_std.group(1) if m_std.group(1) is not None else m_std.group(2)
            sanitized = _sanitize_filename(raw_std, fallback="")
            if sanitized:
                return sanitized
        return None


class KoleniSAM2(ScriptedLoadableModule):
    def __init__(self, parent):
        ScriptedLoadableModule.__init__(self, parent)
        self.parent.title = "KOLENI SAM2 3D Propagator"
        self.parent.categories = ["Active Learning", "Segmentation"]
        self.parent.dependencies = []
        self.parent.contributors = ["KOLENI 4xST Lab"]
        self.parent.helpText = (
            "Полуавтоматическая 3D-разметка сухожилий ST и GT через SAM2.1-Small + ROI Zoom "
            "со встроенным Segment Editor и очередью MONAI Label.\n"
            "Разметьте 1–3 опорных среза и нажмите Ctrl+Shift+S."
        )
        self.parent.acknowledgementText = "Isolated lab module for KOLENI 4xST."


class KoleniSAM2Widget(ScriptedLoadableModuleWidget, VTKObservationMixin):
    def __init__(self, parent=None):
        VTKObservationMixin.__init__(self)
        self.logic = None
        self.markedSlices = set()
        self._lastUndo = None  # (segNodeId, stId, gtId, stArr, gtArr, volNodeId)
        self._lastCleanPrompt = None  # (volNodeId, segNodeId, anchorSlicesSet)
        self._shortcuts = []
        self._isCleanedUp = False
        self._setupCompleted = False
        self._activeVolumeId = None
        self._volumeSegMap = {}  # volNodeId -> segNodeId
        self._currentMonaiSample = None  # {"volNodeId": str, "sample": dict}
        self._deferredVolumeAddPending = False
        self._syncingNodes = False
        self._savedFillOpacity = 0.35
        self.segmentEditorWidget = None
        ScriptedLoadableModuleWidget.__init__(self, parent)

    def setup(self):
        if self._setupCompleted and not self._isCleanedUp:
            self.onAutoDetectNodes(onlyIfEmpty=True)
            return
        ScriptedLoadableModuleWidget.setup(self)
        self._isCleanedUp = False
        self._setupCompleted = True
        self.removeObservers()
        self._clearShortcuts()
        self.logic = KoleniSAM2Logic()

        # --- 1. MONAI Label Queue & Save (port 8000) ---
        monaiCollapsible = ctk.ctkCollapsibleButton()
        monaiCollapsible.text = "1. MONAI Label — очередь сканов и сохранение (порт 8000)"
        monaiCollapsible.collapsed = False
        self.layout.addWidget(monaiCollapsible)
        monaiLayout = qt.QFormLayout(monaiCollapsible)

        monaiUrlRow = qt.QHBoxLayout()
        self.monaiUrlEdit = qt.QLineEdit(DEFAULT_MONAI_URL)
        self.monaiRefreshBtn = qt.QPushButton("Проверить")
        monaiUrlRow.addWidget(self.monaiUrlEdit)
        monaiUrlRow.addWidget(self.monaiRefreshBtn)
        monaiLayout.addRow("Адрес MONAI:", monaiUrlRow)

        self.monaiStrategyCombo = qt.QComboBox()
        self.monaiStrategyCombo.addItem("Следующий по порядку (first)", "first")
        self.monaiStrategyCombo.addItem("Случайный (random)", "random")
        self.monaiStrategyCombo.addItem("Последний (last)", "last")
        monaiLayout.addRow("Стратегия:", self.monaiStrategyCombo)

        self.monaiStatusLabel = qt.QLabel("Статус MONAI Label: не проверен")
        self.monaiStatusLabel.setWordWrap(True)
        monaiLayout.addRow(self.monaiStatusLabel)

        monaiBtnRow = qt.QHBoxLayout()
        self.monaiNextBtn = qt.QPushButton("Следующий")
        self.monaiNextBtn.setMinimumHeight(36)
        self.monaiNextBtn.setStyleSheet(
            "QPushButton { background-color: #2563EB; color: white; font-weight: bold; border-radius: 5px; padding: 4px 10px; }"
            "QPushButton:hover { background-color: #1D4ED8; }"
        )
        self.monaiSaveBtn = qt.QPushButton("Сохранить")
        self.monaiSaveBtn.setMinimumHeight(36)
        self.monaiSaveBtn.setStyleSheet(
            "QPushButton { background-color: #059669; color: white; font-weight: bold; border-radius: 5px; padding: 4px 10px; }"
            "QPushButton:hover { background-color: #047857; }"
        )
        monaiBtnRow.addWidget(self.monaiNextBtn)
        monaiBtnRow.addWidget(self.monaiSaveBtn)
        monaiLayout.addRow(monaiBtnRow)

        # --- 2. SAM2 Server Status Collapsible (port 8001) ---
        srvCollapsible = ctk.ctkCollapsibleButton()
        srvCollapsible.text = "2. GPU-сервер SAM2.1-Small (порт 8001)"
        srvCollapsible.collapsed = False
        self.layout.addWidget(srvCollapsible)
        srvLayout = qt.QFormLayout(srvCollapsible)

        urlRow = qt.QHBoxLayout()
        self.serverUrlEdit = qt.QLineEdit(DEFAULT_SERVER_URL)
        self.pingBtn = qt.QPushButton("Проверить")
        self.startSrvBtn = qt.QPushButton("Запустить сервер")
        urlRow.addWidget(self.serverUrlEdit)
        urlRow.addWidget(self.pingBtn)
        urlRow.addWidget(self.startSrvBtn)
        srvLayout.addRow("Адрес SAM2:", urlRow)

        self.serverStatusLabel = qt.QLabel("Статус: не проверен")
        srvLayout.addRow(self.serverStatusLabel)

        # --- 3. Data & Segments Collapsible ---
        dataCollapsible = ctk.ctkCollapsibleButton()
        dataCollapsible.text = "3. Скан и сегменты (ST / GT)"
        dataCollapsible.collapsed = False
        self.layout.addWidget(dataCollapsible)
        dataLayout = qt.QFormLayout(dataCollapsible)

        self.volumeSelector = slicer.qMRMLNodeComboBox()
        self.volumeSelector.setMRMLScene(slicer.mrmlScene)
        self.volumeSelector.nodeTypes = ["vtkMRMLScalarVolumeNode"]
        self.volumeSelector.showChildNodeTypes = False
        self.volumeSelector.selectNodeUponCreation = True
        self.volumeSelector.addEnabled = False
        self.volumeSelector.removeEnabled = False
        self.volumeSelector.noneEnabled = False
        dataLayout.addRow("МРТ том:", self.volumeSelector)

        self.segSelector = slicer.qMRMLNodeComboBox()
        self.segSelector.setMRMLScene(slicer.mrmlScene)
        self.segSelector.nodeTypes = ["vtkMRMLSegmentationNode"]
        self.segSelector.selectNodeUponCreation = True
        self.segSelector.addEnabled = True
        self.segSelector.removeEnabled = False
        self.segSelector.noneEnabled = False
        dataLayout.addRow("Сегментация:", self.segSelector)

        segBtnRow = qt.QHBoxLayout()
        self.autoDetectBtn = qt.QPushButton("Автовыбор активных ST / GT")
        self.resetEditorEffectBtn = qt.QPushButton("Сбросить инструмент")
        segBtnRow.addWidget(self.autoDetectBtn)
        segBtnRow.addWidget(self.resetEditorEffectBtn)
        dataLayout.addRow(segBtnRow)

        self.stNameEdit = qt.QLineEdit("ST")
        self.gtNameEdit = qt.QLineEdit("GT")
        namesRow = qt.QHBoxLayout()
        namesRow.addWidget(qt.QLabel("Имя ST:"))
        namesRow.addWidget(self.stNameEdit)
        namesRow.addWidget(qt.QLabel("Имя GT:"))
        namesRow.addWidget(self.gtNameEdit)
        dataLayout.addRow(namesRow)

        # --- 4. Embedded Segment Editor ---
        editorCollapsible = ctk.ctkCollapsibleButton()
        editorCollapsible.text = "4. Редактор сегментов (ST / GT)"
        editorCollapsible.collapsed = False
        self.layout.addWidget(editorCollapsible)
        editorLayout = qt.QVBoxLayout(editorCollapsible)

        # 2D Fill / Outline opacity controls (persists automatically across all scans)
        visRow1 = qt.QHBoxLayout()
        self.outlineOnlyBtn = qt.QPushButton("Только контуры (Ctrl+Shift+O)")
        self.outlineOnlyBtn.setCheckable(True)
        self.outlineOnlyBtn.setChecked(True)
        self.outlineOnlyBtn.setStyleSheet(
            "QPushButton { padding: 4px 8px; border-radius: 4px; }"
            "QPushButton:checked { background-color: #0F766E; color: white; font-weight: bold; }"
        )
        visRow1.addWidget(self.outlineOnlyBtn)
        editorLayout.addLayout(visRow1)

        visForm = qt.QFormLayout()
        fillRow = qt.QHBoxLayout()
        self.fillOpacitySlider = qt.QSlider(qt.Qt.Horizontal)
        self.fillOpacitySlider.setRange(0, 100)
        self.fillOpacitySlider.setSingleStep(5)
        self.fillOpacitySlider.setValue(0)
        self.fillOpacityLabel = qt.QLabel("0%")
        self.fillOpacityLabel.setMinimumWidth(36)
        fillRow.addWidget(self.fillOpacitySlider)
        fillRow.addWidget(self.fillOpacityLabel)
        visForm.addRow("Заливка 2D:", fillRow)

        outlineRow = qt.QHBoxLayout()
        self.outlineOpacitySlider = qt.QSlider(qt.Qt.Horizontal)
        self.outlineOpacitySlider.setRange(0, 100)
        self.outlineOpacitySlider.setSingleStep(5)
        self.outlineOpacitySlider.setValue(100)
        self.outlineOpacityLabel = qt.QLabel("100%")
        self.outlineOpacityLabel.setMinimumWidth(36)
        outlineRow.addWidget(self.outlineOpacitySlider)
        outlineRow.addWidget(self.outlineOpacityLabel)
        visForm.addRow("Контур 2D:", outlineRow)
        editorLayout.addLayout(visForm)

        self.segmentEditorWidget = slicer.qMRMLSegmentEditorWidget()
        self.segmentEditorWidget.setMRMLScene(slicer.mrmlScene)
        self.segmentEditorWidget.setSegmentationNodeSelectorVisible(False)
        self.segmentEditorWidget.setSourceVolumeNodeSelectorVisible(False)
        self.segmentEditorWidget.setMRMLSegmentEditorNode(self.logic.getSegmentEditorNode())
        editorLayout.addWidget(self.segmentEditorWidget)

        # --- 5. Propagation Controls ---
        propCollapsible = ctk.ctkCollapsibleButton()
        propCollapsible.text = "5. 3D-пропагация и параметры"
        propCollapsible.collapsed = False
        self.layout.addWidget(propCollapsible)
        propLayout = qt.QFormLayout(propCollapsible)

        self.promptModeCombo = qt.QComboBox()
        self.promptModeCombo.addItem("Точный контур на 1–3 срезах (Mask prompt — реком.)", "mask")
        self.promptModeCombo.addItem("Быстрые мазки/рамки габаритов (Box prompt)", "box")
        propLayout.addRow("Режим подсказки:", self.promptModeCombo)

        thrRow = qt.QHBoxLayout()
        self.threshStSpin = qt.QDoubleSpinBox()
        self.threshStSpin.setRange(-5.0, 10.0)
        self.threshStSpin.setSingleStep(0.25)
        self.threshStSpin.setValue(3.0)
        self.threshGtSpin = qt.QDoubleSpinBox()
        self.threshGtSpin.setRange(-5.0, 10.0)
        self.threshGtSpin.setSingleStep(0.25)
        self.threshGtSpin.setValue(3.5)
        thrRow.addWidget(qt.QLabel("Порог ST:"))
        thrRow.addWidget(self.threshStSpin)
        thrRow.addWidget(qt.QLabel("Порог GT:"))
        thrRow.addWidget(self.threshGtSpin)
        propLayout.addRow("Калибровка краёв:", thrRow)

        self.preserveAnchorsCheck = qt.QCheckBox("Сохранять ручные опорные срезы 1-в-1")
        self.preserveAnchorsCheck.setChecked(True)
        propLayout.addRow(self.preserveAnchorsCheck)

        anchorRow = qt.QHBoxLayout()
        self.markSliceBtn = qt.QPushButton("★ Отметить текущий Red-срез (Ctrl+Shift+A)")
        self.clearMarksBtn = qt.QPushButton("Сбросить ★")
        anchorRow.addWidget(self.markSliceBtn)
        anchorRow.addWidget(self.clearMarksBtn)
        propLayout.addRow(anchorRow)

        self.markedSlicesLabel = qt.QLabel("Опорные срезы: авто (все нарисованные срезы)")
        propLayout.addRow(self.markedSlicesLabel)

        self.propagateBtn = qt.QPushButton("▶ Достроить 3D по всему объёму (Ctrl+Shift+S)")
        self.propagateBtn.setMinimumHeight(44)
        self.propagateBtn.setStyleSheet(
            "QPushButton { background-color: #EB5E28; color: white; font-weight: bold; font-size: 13px; border-radius: 6px; }"
            "QPushButton:hover { background-color: #D44D1A; }"
        )
        propLayout.addRow(self.propagateBtn)

        actionRow2 = qt.QHBoxLayout()
        self.undoBtn = qt.QPushButton("↺ Отменить последнюю пропагацию")
        self.undoBtn.setEnabled(False)
        self.clearAllSegBtn = qt.QPushButton("Очистить ST/GT полностью")
        actionRow2.addWidget(self.undoBtn)
        actionRow2.addWidget(self.clearAllSegBtn)
        propLayout.addRow(actionRow2)

        # --- 6. Telemetry ---
        telCollapsible = ctk.ctkCollapsibleButton()
        telCollapsible.text = "6. Биомеханика 4×ST и лог"
        telCollapsible.collapsed = False
        self.layout.addWidget(telCollapsible)
        telLayout = qt.QVBoxLayout(telCollapsible)

        self.telemetryLabel = qt.QLabel("Ожидание расчёта...")
        self.telemetryLabel.setWordWrap(True)
        self.telemetryLabel.setStyleSheet("font-weight: bold; padding: 6px;")
        telLayout.addWidget(self.telemetryLabel)

        # Connections
        self.monaiRefreshBtn.clicked.connect(lambda _checked=False: self.onRefreshMonaiInfo(silent=False))
        self.monaiNextBtn.clicked.connect(lambda _checked=False: self.onMonaiNextSample())
        self.monaiSaveBtn.clicked.connect(lambda _checked=False: self.onMonaiSaveLabel())

        self.pingBtn.clicked.connect(lambda _checked=False: self.onPingServer())
        self.startSrvBtn.clicked.connect(lambda _checked=False: self.onStartServer())
        self.autoDetectBtn.clicked.connect(lambda _checked=False: self.onAutoDetectNodes(False))
        self.resetEditorEffectBtn.clicked.connect(lambda _checked=False: self.onResetSegmentEditorEffect())

        self.volumeSelector.connect("currentNodeChanged(vtkMRMLNode*)", self.onVolumeSelectionChanged)
        self.segSelector.connect("currentNodeChanged(vtkMRMLNode*)", self.onSegmentationSelectionChanged)

        self.outlineOnlyBtn.toggled.connect(self.onOutlineOnlyToggled)
        self.fillOpacitySlider.valueChanged.connect(self.onFillOpacityChanged)
        self.outlineOpacitySlider.valueChanged.connect(self.onOutlineOpacityChanged)

        self.promptModeCombo.currentIndexChanged.connect(self.onPromptModeChanged)
        self.markSliceBtn.clicked.connect(lambda _checked=False: self.onMarkCurrentRedSlice())
        self.clearMarksBtn.clicked.connect(lambda _checked=False: self.onClearMarkedSlices())
        self.propagateBtn.clicked.connect(lambda _checked=False: self.onPropagate())
        self.undoBtn.clicked.connect(lambda _checked=False: self.onUndo())
        self.clearAllSegBtn.clicked.connect(lambda _checked=False: self.onClearSegments())

        # Scene Observers
        self.addObserver(slicer.mrmlScene, slicer.mrmlScene.StartCloseEvent, self.onSceneStartClose)
        self.addObserver(slicer.mrmlScene, slicer.mrmlScene.EndCloseEvent, self.onSceneEndClose)
        self.addObserver(slicer.mrmlScene, slicer.mrmlScene.EndImportEvent, self.onSceneEndImport)
        self.addObserver(slicer.mrmlScene, slicer.mrmlScene.NodeAddedEvent, self.onNodeAdded)

        self.installGlobalShortcuts()
        self.layout.addStretch(1)
        self.onAutoDetectNodes()
        self.onPingServer()
        self.onRefreshMonaiInfo(silent=True)

    # --- Lifecycle & Scene Observers (R1 / R2) ---

    def enter(self):
        if self._isCleanedUp or slicer.mrmlScene.IsClosing():
            return
        if self.segmentEditorWidget is not None and self.logic is not None:
            self.segmentEditorWidget.setMRMLScene(slicer.mrmlScene)
            self.segmentEditorWidget.setMRMLSegmentEditorNode(self.logic.getSegmentEditorNode())
        self.onAutoDetectNodes(onlyIfEmpty=True)
        self._syncSegmentEditor()

    def exit(self):
        self.onResetSegmentEditorEffect()

    def cleanup(self):
        if self._isCleanedUp:
            return
        self._isCleanedUp = True
        self._setupCompleted = False
        self._deferredVolumeAddPending = False
        try:
            self.removeObservers()
        except Exception:
            pass
        self._clearShortcuts()
        if self.segmentEditorWidget is not None:
            try:
                self.segmentEditorWidget.setActiveEffect(None)
                self.segmentEditorWidget.setMRMLSegmentEditorNode(None)
            except Exception:
                pass

    def _clearShortcuts(self):
        for sc in list(self._shortcuts):
            try:
                sc.setEnabled(False)
                sc.setParent(None)
                sc.deleteLater()
            except Exception:
                pass
        self._shortcuts.clear()

    def installGlobalShortcuts(self):
        """Register global Slicer shortcuts idempotently so doctor stays in the module panel."""
        self._clearShortcuts()
        mw = slicer.util.mainWindow()
        if mw is None:
            return
        for seq, cb in [
            ("Ctrl+Shift+S", self.onPropagate),
            ("Ctrl+Shift+A", self.onMarkCurrentRedSlice),
            ("Ctrl+Shift+O", self.onToggleOutlineShortcut),
        ]:
            sc = qt.QShortcut(qt.QKeySequence(seq), mw)
            sc.setContext(qt.Qt.ApplicationShortcut)
            sc.activated.connect(cb)
            self._shortcuts.append(sc)

    def onResetSegmentEditorEffect(self):
        if self.segmentEditorWidget is not None:
            try:
                self.segmentEditorWidget.setActiveEffect(None)
            except Exception:
                pass

    def onSceneStartClose(self, caller, event):
        self._activeVolumeId = None
        self._volumeSegMap.clear()
        self._lastUndo = None
        self._lastCleanPrompt = None
        self._currentMonaiSample = None
        self.markedSlices.clear()
        if hasattr(self, "undoBtn"):
            self.undoBtn.setEnabled(False)
        if hasattr(self, "markedSlicesLabel"):
            self.markedSlicesLabel.setText("Опорные срезы: авто (все нарисованные срезы)")
        if self.segmentEditorWidget is not None:
            try:
                self.segmentEditorWidget.setActiveEffect(None)
                self.segmentEditorWidget.setSegmentationNode(None)
                self.segmentEditorWidget.setSourceVolumeNode(None)
            except Exception:
                pass

    def onSceneEndClose(self, caller, event):
        if self._isCleanedUp:
            return
        if self.segmentEditorWidget is not None and self.logic is not None:
            try:
                self.segmentEditorWidget.setMRMLScene(slicer.mrmlScene)
                self.segmentEditorWidget.setMRMLSegmentEditorNode(self.logic.getSegmentEditorNode())
            except Exception:
                pass

    def onSceneEndImport(self, caller, event):
        if self._isCleanedUp or slicer.mrmlScene.IsClosing():
            return
        self.onAutoDetectNodes(onlyIfEmpty=True)

    @vtk.calldata_type(vtk.VTK_OBJECT)
    def onNodeAdded(self, caller, event, calldata):
        if self._isCleanedUp or slicer.mrmlScene.IsClosing():
            return
        if calldata is not None and calldata.GetClassName() == "vtkMRMLScalarVolumeNode":
            if not self._deferredVolumeAddPending:
                self._deferredVolumeAddPending = True
                qt.QTimer.singleShot(0, self._onDeferredVolumeAdded)

    def _onDeferredVolumeAdded(self):
        self._deferredVolumeAddPending = False
        try:
            if self._isCleanedUp or slicer.mrmlScene.IsClosing():
                return
            if not hasattr(self, "volumeSelector") or self.volumeSelector is None:
                return
            self.onAutoDetectNodes(onlyIfEmpty=True)
        except RuntimeError:
            pass

    # --- Node Selection & Per-Volume Segmentation Binding (R1 / R2) ---

    def _getScalarVolumes(self) -> list:
        vols = slicer.util.getNodesByClass("vtkMRMLScalarVolumeNode")
        return [v for v in vols if v is not None and v.GetClassName() == "vtkMRMLScalarVolumeNode"]

    def _getRefVolumeIdForSeg(self, segNode) -> str | None:
        refRole = getattr(slicer.vtkMRMLSegmentationNode, "GetReferenceImageGeometryReferenceRole", None)
        role = refRole() if callable(refRole) else "referenceImageGeometryRef"
        return segNode.GetNodeReferenceID(role)

    def _findOrCreateSegmentationForVolume(self, volNode):
        volId = volNode.GetID()
        mappedSegId = self._volumeSegMap.get(volId)
        if mappedSegId:
            mappedSeg = slicer.mrmlScene.GetNodeByID(mappedSegId)
            if mappedSeg is not None and mappedSeg.GetClassName() == "vtkMRMLSegmentationNode":
                return mappedSeg

        segs = slicer.util.getNodesByClass("vtkMRMLSegmentationNode")
        claimedByOther = {sId for vId, sId in self._volumeSegMap.items() if vId != volId}

        # 1. Prefer segmentation whose reference geometry already points to this volume
        for seg in segs:
            if seg.GetID() in claimedByOther:
                continue
            if self._getRefVolumeIdForSeg(seg) == volId:
                self._volumeSegMap[volId] = seg.GetID()
                return seg

        # 2. Fallback to an unclaimed segmentation with no reference geometry set yet
        for seg in segs:
            if seg.GetID() in claimedByOther:
                continue
            if not self._getRefVolumeIdForSeg(seg):
                self._volumeSegMap[volId] = seg.GetID()
                return seg

        # 3. Create a dedicated segmentation node for this volume so other volumes' masks are preserved
        baseName = "Segmentation" if not segs else f"Segmentation_{volNode.GetName()}"
        newSeg = slicer.mrmlScene.AddNewNodeByClass("vtkMRMLSegmentationNode", baseName)
        newSeg.CreateDefaultDisplayNodes()
        newSeg.SetReferenceImageGeometryParameterFromVolumeNode(volNode)
        self._volumeSegMap[volId] = newSeg.GetID()
        return newSeg

    def _syncSegmentEditor(self, volNode=None, segNode=None):
        if self.segmentEditorWidget is None or self._isCleanedUp or slicer.mrmlScene.IsClosing():
            return
        if volNode is None:
            volNode = self.volumeSelector.currentNode()
        if segNode is None:
            segNode = self.segSelector.currentNode()
        if volNode is not None and volNode.GetClassName() != "vtkMRMLScalarVolumeNode":
            volNode = None
        if self.logic is not None and self.segmentEditorWidget.mrmlSegmentEditorNode() is None:
            self.segmentEditorWidget.setMRMLSegmentEditorNode(self.logic.getSegmentEditorNode())
        self.segmentEditorWidget.setSegmentationNode(segNode)
        self.segmentEditorWidget.setSourceVolumeNode(volNode)
        self._applyDisplayOpacity(segNode)

    def onToggleOutlineShortcut(self):
        if hasattr(self, "outlineOnlyBtn") and self.outlineOnlyBtn is not None:
            self.outlineOnlyBtn.setChecked(not bool(self.outlineOnlyBtn.checked))

    def onOutlineOnlyToggled(self, checked):
        prev = self.fillOpacitySlider.blockSignals(True)
        try:
            if checked:
                cur_val = int(self.fillOpacitySlider.value) / 100.0
                if cur_val > 0.01:
                    self._savedFillOpacity = cur_val
                self.fillOpacitySlider.setValue(0)
                self.fillOpacityLabel.setText("0%")
                if int(self.outlineOpacitySlider.value) == 0:
                    prev_o = self.outlineOpacitySlider.blockSignals(True)
                    try:
                        self.outlineOpacitySlider.setValue(100)
                        self.outlineOpacityLabel.setText("100%")
                    finally:
                        self.outlineOpacitySlider.blockSignals(prev_o)
            else:
                restore_pct = max(10, int(round(self._savedFillOpacity * 100)))
                self.fillOpacitySlider.setValue(restore_pct)
                self.fillOpacityLabel.setText(f"{restore_pct}%")
        finally:
            self.fillOpacitySlider.blockSignals(prev)
        self._applyDisplayOpacity()

    def onFillOpacityChanged(self, val):
        self.fillOpacityLabel.setText(f"{int(val)}%")
        if int(val) > 0:
            self._savedFillOpacity = int(val) / 100.0
        prev = self.outlineOnlyBtn.blockSignals(True)
        try:
            self.outlineOnlyBtn.setChecked(int(val) == 0)
        finally:
            self.outlineOnlyBtn.blockSignals(prev)
        self._applyDisplayOpacity()

    def onOutlineOpacityChanged(self, val):
        self.outlineOpacityLabel.setText(f"{int(val)}%")
        self._applyDisplayOpacity()

    def _applyDisplayOpacity(self, segNode=None):
        if self._isCleanedUp or slicer.mrmlScene.IsClosing():
            return
        if segNode is None and hasattr(self, "segSelector") and self.segSelector is not None:
            segNode = self.segSelector.currentNode()
        if segNode is None:
            return
        segNode.CreateDefaultDisplayNodes()
        disp = segNode.GetDisplayNode()
        if disp is None:
            return
        fill_op = int(self.fillOpacitySlider.value) / 100.0 if hasattr(self, "fillOpacitySlider") else 0.0
        out_op = int(self.outlineOpacitySlider.value) / 100.0 if hasattr(self, "outlineOpacitySlider") else 1.0
        disp.SetVisibility2DFill(fill_op > 0.0)
        disp.SetOpacity2DFill(fill_op)
        disp.SetVisibility2DOutline(out_op > 0.0)
        disp.SetOpacity2DOutline(out_op)
        disp.SetSliceIntersectionThickness(1)

    def _setSelectorNodeBlocked(self, selector, node):
        prev = selector.blockSignals(True)
        try:
            selector.setCurrentNode(node)
        finally:
            selector.blockSignals(prev)

    def onVolumeSelectionChanged(self, volNode):
        if self._isCleanedUp or self._syncingNodes or slicer.mrmlScene.IsClosing():
            return
        if volNode is None:
            self._activeVolumeId = None
            self._syncSegmentEditor(None, self.segSelector.currentNode())
            return
        if volNode.GetClassName() != "vtkMRMLScalarVolumeNode":
            return

        newVolId = volNode.GetID()
        volumeChanged = self._activeVolumeId != newVolId
        self._syncingNodes = True
        try:
            if volumeChanged:
                self._activeVolumeId = newVolId
                self.markedSlices.clear()
                self._lastCleanPrompt = None
                self._lastUndo = None
                if hasattr(self, "undoBtn"):
                    self.undoBtn.setEnabled(False)
                if hasattr(self, "markedSlicesLabel"):
                    self.markedSlicesLabel.setText("Опорные срезы: авто (все нарисованные срезы)")

            segNode = self._findOrCreateSegmentationForVolume(volNode)
            if segNode is not None and self.segSelector.currentNode() != segNode:
                self._setSelectorNodeBlocked(self.segSelector, segNode)

            if segNode is not None:
                stName = self.stNameEdit.text.strip() or "ST"
                gtName = self.gtNameEdit.text.strip() or "GT"
                self.logic.ensureTendonSegments(segNode, volNode, stName, gtName)
                self._volumeSegMap[newVolId] = segNode.GetID()

            self._syncSegmentEditor(volNode, segNode)
            if slicer.app.layoutManager():
                slicer.util.setSliceViewerLayers(background=volNode, fit=volumeChanged)
        finally:
            self._syncingNodes = False

    def onSegmentationSelectionChanged(self, segNode):
        if self._isCleanedUp or self._syncingNodes or slicer.mrmlScene.IsClosing():
            return
        volNode = self.volumeSelector.currentNode()
        if volNode is not None and volNode.GetClassName() != "vtkMRMLScalarVolumeNode":
            volNode = None

        self._syncingNodes = True
        try:
            if segNode is not None and volNode is not None:
                stName = self.stNameEdit.text.strip() or "ST"
                gtName = self.gtNameEdit.text.strip() or "GT"
                self.logic.ensureTendonSegments(segNode, volNode, stName, gtName)
                self._volumeSegMap[volNode.GetID()] = segNode.GetID()
            self._syncSegmentEditor(volNode, segNode)
        finally:
            self._syncingNodes = False

    def onAutoDetectNodes(self, onlyIfEmpty=False):
        """Auto-select active MRI scalar volume and ensure ST & GT segments exist."""
        if self._isCleanedUp or slicer.mrmlScene.IsClosing():
            return

        self._syncingNodes = True
        try:
            currentVol = self.volumeSelector.currentNode()
            if currentVol is not None and currentVol.GetClassName() != "vtkMRMLScalarVolumeNode":
                currentVol = None

            volNode = currentVol
            if not onlyIfEmpty or volNode is None:
                appLogic = slicer.app.applicationLogic()
                selNode = appLogic.GetSelectionNode() if appLogic else None
                if selNode and selNode.GetActiveVolumeID():
                    activeNode = slicer.mrmlScene.GetNodeByID(selNode.GetActiveVolumeID())
                    if activeNode is not None and activeNode.GetClassName() == "vtkMRMLScalarVolumeNode":
                        volNode = activeNode
                if volNode is None:
                    scalarVols = self._getScalarVolumes()
                    if scalarVols:
                        volNode = scalarVols[-1]
                if volNode is not None and self.volumeSelector.currentNode() != volNode:
                    self._setSelectorNodeBlocked(self.volumeSelector, volNode)

            volChanged = volNode is not None and self._activeVolumeId != volNode.GetID()
            if volNode is not None:
                if volChanged:
                    self._activeVolumeId = volNode.GetID()
                    self.markedSlices.clear()
                    self._lastCleanPrompt = None
                    self._lastUndo = None
                    if hasattr(self, "undoBtn"):
                        self.undoBtn.setEnabled(False)
                    if hasattr(self, "markedSlicesLabel"):
                        self.markedSlicesLabel.setText("Опорные срезы: авто (все нарисованные срезы)")

            segNode = self.segSelector.currentNode()
            if volNode is not None:
                if not onlyIfEmpty or segNode is None:
                    segNode = self._findOrCreateSegmentationForVolume(volNode)
                    if segNode is not None and self.segSelector.currentNode() != segNode:
                        self._setSelectorNodeBlocked(self.segSelector, segNode)
                elif segNode is not None:
                    self._volumeSegMap[volNode.GetID()] = segNode.GetID()

                if segNode is not None:
                    stName = self.stNameEdit.text.strip() or "ST"
                    gtName = self.gtNameEdit.text.strip() or "GT"
                    self.logic.ensureTendonSegments(segNode, volNode, stName, gtName)
                    self._volumeSegMap[volNode.GetID()] = segNode.GetID()

                if slicer.app.layoutManager():
                    slicer.util.setSliceViewerLayers(background=volNode, fit=False)

            self._syncSegmentEditor(volNode, segNode)
        finally:
            self._syncingNodes = False

    # --- MONAI Label Integration (R3) ---

    def _formatMonaiOfflineMessage(self, monaiUrl: str, exc: Exception) -> str:
        return (
            f"⚠️ MONAI Label недоступен на {monaiUrl} ({exc}).\n"
            f"Запустите сервер: {MONAI_START_SCRIPT}\n"
            "SAM2 (порт 8001) и встроенный Segment Editor продолжают работать локально."
        )

    def _reportMonaiError(
        self,
        monaiUrl: str,
        exc: Exception,
        showDialog: bool = True,
        actionLabel: str = "MONAI Label",
        isServerError: bool = True,
    ):
        if isServerError:
            msg = self._formatMonaiOfflineMessage(monaiUrl, exc)
            self.monaiStatusLabel.setText(msg)
            self.monaiStatusLabel.setStyleSheet("color: #D97706; font-weight: bold;")
            if showDialog:
                slicer.util.errorDisplay(
                    f"Не удалось связаться с MONAI Label ({actionLabel}) на {monaiUrl}.\n\n"
                    f"Причина: {exc}\n\n"
                    f"Как запустить MONAI Label (порт 8000):\n{MONAI_START_SCRIPT}\n\n"
                    "Локальная разметка в Segment Editor и 3D-пропагация SAM2 (порт 8001) по-прежнему доступны.",
                    windowTitle="MONAI Label недоступен",
                )
        else:
            msg = f"❌ Ошибка локальной обработки ({actionLabel}): {exc}"
            self.monaiStatusLabel.setText(msg)
            self.monaiStatusLabel.setStyleSheet("color: #DC2626; font-weight: bold;")
            if showDialog:
                slicer.util.errorDisplay(
                    f"Ошибка при выполнении «{actionLabel}»:\n\n{exc}",
                    windowTitle=f"MONAI Label — Ошибка ({actionLabel})",
                )

    def _updateMonaiStrategiesAndStatus(self, info: dict, extraPrefix: str | None = None):
        strategies = info.get("strategies") or {}
        if isinstance(strategies, dict) and strategies:
            prevData = self.monaiStrategyCombo.itemData(self.monaiStrategyCombo.currentIndex)
            self.monaiStrategyCombo.clear()
            for key, meta in strategies.items():
                desc = meta.get("description", "") if isinstance(meta, dict) else ""
                label = f"{key} — {desc}" if desc else str(key)
                self.monaiStrategyCombo.addItem(label, str(key))
            # Prefer `first_unlocked` for safe multi-user labeling if server provides it
            idx_unlocked = self.monaiStrategyCombo.findData("first_unlocked")
            if prevData and prevData != "first":
                idx = self.monaiStrategyCombo.findData(prevData)
                if idx >= 0:
                    self.monaiStrategyCombo.setCurrentIndex(idx)
            elif idx_unlocked >= 0:
                self.monaiStrategyCombo.setCurrentIndex(idx_unlocked)
            elif prevData:
                idx = self.monaiStrategyCombo.findData(prevData)
                if idx >= 0:
                    self.monaiStrategyCombo.setCurrentIndex(idx)

        ds = info.get("datastore") or {}
        completed = ds.get("completed", "?")
        total = ds.get("total", "?")
        prefix = extraPrefix or "✅ MONAI Label онлайн"
        self.monaiStatusLabel.setText(f"{prefix} | Размечено: {completed}/{total}")
        self.monaiStatusLabel.setStyleSheet("color: #10B981; font-weight: bold;")

    def onRefreshMonaiInfo(self, silent: bool = False) -> bool:
        monaiUrl = self.monaiUrlEdit.text.strip().rstrip("/")
        client = MonaiLabelClient(monaiUrl, timeout=2.0)
        try:
            info = client.info(timeout=2.0)
            self._updateMonaiStrategiesAndStatus(info)
            return True
        except (
            urllib.error.URLError,
            urllib.error.HTTPError,
            ConnectionRefusedError,
            TimeoutError,
            OSError,
            json.JSONDecodeError,
        ) as exc:
            self._reportMonaiError(monaiUrl, exc, showDialog=not silent, actionLabel="проверка статуса")
            return False

    def _hasUnsavedSegmentationVoxels(self) -> bool:
        volNode = self.volumeSelector.currentNode()
        segNode = self.segSelector.currentNode()
        if not (volNode and segNode) or volNode.GetClassName() != "vtkMRMLScalarVolumeNode":
            return False
        seg = segNode.GetSegmentation()
        if seg is None or seg.GetNumberOfSegments() == 0:
            return False
        stName = self.stNameEdit.text.strip() or "ST"
        gtName = self.gtNameEdit.text.strip() or "GT"
        for name in (stName, gtName):
            sid = seg.GetSegmentIdBySegmentName(name)
            if sid:
                arr = self.logic.readSegmentArray(segNode, sid, volNode)
                if (arr > 0).any():
                    return True
        return False

    def onMonaiNextSample(self, confirm=None) -> bool:
        """Fetch next sample from MONAI Label (port 8000) before clearing scene and load volume/label."""
        interactive = confirm is None
        if interactive and self._hasUnsavedSegmentationVoxels():
            if not slicer.util.confirmOkCancelDisplay(
                "В текущей сцене есть несохранённая разметка ST/GT.\n"
                "Загрузить следующий скан из MONAI Label и очистить текущую сцену?",
                windowTitle="MONAI Label — Следующий скан",
            ):
                return False

        monaiUrl = self.monaiUrlEdit.text.strip().rstrip("/")
        strategy = str(self.monaiStrategyCombo.currentData or "first")
        client = MonaiLabelClient(monaiUrl, timeout=15.0)

        tmpDir = None
        qt.QApplication.setOverrideCursor(qt.Qt.WaitCursor)
        try:
            # 1. Fetch next sample BEFORE clearing the current scene!
            sample = client.next_sample(strategy=strategy, client_id=_default_client_id())
            if not sample or not sample.get("id"):
                self.monaiStatusLabel.setText("ℹ️ В MONAI Label не осталось неразмеченных сканов.")
                self.monaiStatusLabel.setStyleSheet("color: #2563EB; font-weight: bold;")
                if interactive:
                    slicer.util.infoDisplay("В очереди MONAI Label не осталось неразмеченных сканов.")
                return False

            imageId = str(sample["id"])
            localPath = sample.get("path")
            if localPath and os.path.isfile(localPath):
                loadPath = localPath
            else:
                tmpDir = tempfile.mkdtemp(prefix="koleni_monai_next_")
                loadPath = client.download_image(imageId, tmpDir, fallback_name=sample.get("name"))

            # Pre-fetch existing 'original' label if present before clearing scene
            origLabelPath = None
            if client.label_exists(imageId, tag="original"):
                if tmpDir is None:
                    tmpDir = tempfile.mkdtemp(prefix="koleni_monai_next_")
                origLabelPath = client.download_label(imageId, "original", tmpDir)

            # 2. Clear scene safely and load the new volume + segmentation
            try:
                self.onResetSegmentEditorEffect()
                slicer.mrmlScene.Clear(0)

                volNode = slicer.util.loadVolume(loadPath)
                if volNode is None:
                    raise MonaiLocalError(f"Slicer не смог загрузить файл тома: {loadPath}")
                volNode.SetName(imageId)

                self._currentMonaiSample = {"volNodeId": volNode.GetID(), "sample": sample}
                self.onAutoDetectNodes(onlyIfEmpty=False)

                segNode = self.segSelector.currentNode()
                stName = self.stNameEdit.text.strip() or "ST"
                gtName = self.gtNameEdit.text.strip() or "GT"
                stId, gtId = self.logic.ensureTendonSegments(segNode, volNode, stName, gtName)

                if origLabelPath and os.path.isfile(origLabelPath):
                    self.logic.importLabelFileIntoSegments(origLabelPath, segNode, stId, gtId, volNode)

                if slicer.app.layoutManager():
                    slicer.util.resetSliceViews()
                    slicer.util.setSliceViewerLayers(background=volNode, fit=True)

                self._syncSegmentEditor(volNode, segNode)
            except Exception as local_exc:
                raise MonaiLocalError(str(local_exc)) from local_exc

            try:
                info = client.info(timeout=2.0)
                self._updateMonaiStrategiesAndStatus(info, extraPrefix=f"✅ Скан «{imageId}» загружен")
            except Exception:
                self.monaiStatusLabel.setText(f"✅ Скан «{imageId}» загружен из MONAI Label")
                self.monaiStatusLabel.setStyleSheet("color: #10B981; font-weight: bold;")

            slicer.util.showStatusMessage(f"MONAI Label: загружен скан {imageId}", 4000)
            return True
        except (MonaiLocalError, RuntimeError) as exc:
            self._reportMonaiError(
                monaiUrl, exc, showDialog=interactive, actionLabel="Следующий", isServerError=False
            )
            return False
        except (
            urllib.error.URLError,
            urllib.error.HTTPError,
            http.client.HTTPException,
            ConnectionRefusedError,
            TimeoutError,
            OSError,
            json.JSONDecodeError,
            MonaiLabelError,
        ) as exc:
            self._reportMonaiError(
                monaiUrl, exc, showDialog=interactive, actionLabel="Следующий", isServerError=True
            )
            return False
        finally:
            qt.QApplication.restoreOverrideCursor()
            if tmpDir and os.path.isdir(tmpDir):
                shutil.rmtree(tmpDir, ignore_errors=True)

    @staticmethod
    def _exportNodeWithoutMutatingStorage(node, out_path: str) -> bool:
        """Export MRML node to out_path without mutating existing StorageNode FileName."""
        if hasattr(slicer.util, "exportNode"):
            return bool(slicer.util.exportNode(node, out_path))
        storage_node = node.GetStorageNode() if hasattr(node, "GetStorageNode") else None
        orig_fn = storage_node.GetFileName() if storage_node else None
        try:
            return bool(slicer.util.saveNode(node, out_path))
        finally:
            cur_storage = node.GetStorageNode() if hasattr(node, "GetStorageNode") else None
            if cur_storage is not None and orig_fn:
                cur_storage.SetFileName(orig_fn)

    def onMonaiSaveLabel(self, confirm=None) -> bool:
        """Export ST (1) and GT (2) NIfTI aligned with active volume and upload to MONAI Label."""
        interactive = confirm is None
        self.onAutoDetectNodes(onlyIfEmpty=True)
        volNode = self.volumeSelector.currentNode()
        segNode = self.segSelector.currentNode()
        if not (volNode and segNode):
            if interactive:
                slicer.util.errorDisplay("Выберите МРТ том и узел Segmentation перед сохранением.")
            return False

        stName = self.stNameEdit.text.strip() or "ST"
        gtName = self.gtNameEdit.text.strip() or "GT"
        stId, gtId = self.logic.ensureTendonSegments(segNode, volNode, stName, gtName)
        stArr = self.logic.readSegmentArray(segNode, stId, volNode)
        gtArr = self.logic.readSegmentArray(segNode, gtId, volNode)
        if not (stArr > 0).any() and not (gtArr > 0).any():
            self.monaiStatusLabel.setText("⚠️ Сегменты ST и GT пустые — сохранение отменено.")
            self.monaiStatusLabel.setStyleSheet("color: #D97706; font-weight: bold;")
            if interactive:
                slicer.util.warningDisplay("Оба сегмента ST и GT пустые. Сначала разметьте хотя бы один срез.")
            return False

        if self._currentMonaiSample and self._currentMonaiSample.get("volNodeId") == volNode.GetID():
            imageId = str(self._currentMonaiSample["sample"]["id"])
        else:
            storageNode = volNode.GetStorageNode()
            if storageNode and storageNode.GetFileName():
                imageId = _strip_nii_ext(storageNode.GetFileName())
            else:
                imageId = volNode.GetName()

        monaiUrl = self.monaiUrlEdit.text.strip().rstrip("/")
        client = MonaiLabelClient(monaiUrl, timeout=30.0)

        tmpDir = tempfile.mkdtemp(prefix="koleni_monai_save_")
        labelmapNode = None
        safeUploadBase = _sanitize_filename(imageId, fallback="scan")
        qt.QApplication.setOverrideCursor(qt.Qt.WaitCursor)
        try:
            # Verify image is registered in MONAI Label datastore
            if not client.image_exists(imageId):
                if confirm is False:
                    return False
                if interactive:
                    qt.QApplication.restoreOverrideCursor()
                    ok = slicer.util.confirmOkCancelDisplay(
                        f"Скан «{imageId}» не найден в базе MONAI Label ({monaiUrl}).\n\n"
                        "Загрузить МРТ-том в базу MONAI Label и сохранить разметку ST/GT?",
                        windowTitle="MONAI Label — Новый скан",
                    )
                    qt.QApplication.setOverrideCursor(qt.Qt.WaitCursor)
                    if not ok:
                        return False

                tmpVolPath = os.path.join(tmpDir, "volume.nii.gz")
                try:
                    exported = self._exportNodeWithoutMutatingStorage(volNode, tmpVolPath)
                    if not exported or not os.path.isfile(tmpVolPath):
                        raise MonaiLocalError(f"Не удалось экспортировать том {imageId} в {tmpVolPath}")
                except MonaiLocalError:
                    raise
                except Exception as export_exc:
                    raise MonaiLocalError(f"Не удалось экспортировать том {imageId}: {export_exc}") from export_exc

                client.upload_image(
                    imageId,
                    tmpVolPath,
                    params={"client_id": "koleni-slicer"},
                    upload_filename=f"{safeUploadBase}.nii.gz",
                )

            # Deterministic export: [stId, gtId] -> 1=ST, 2=GT
            tmpLblPath = os.path.join(tmpDir, "label.nii.gz")
            try:
                labelmapNode = slicer.mrmlScene.AddNewNodeByClass("vtkMRMLLabelMapVolumeNode")
                saveIds = vtk.vtkStringArray()
                saveIds.InsertNextValue(stId)
                saveIds.InsertNextValue(gtId)
                slicer.modules.segmentations.logic().ExportSegmentsToLabelmapNode(segNode, saveIds, labelmapNode, volNode)
                if not self._exportNodeWithoutMutatingStorage(labelmapNode, tmpLblPath) or not os.path.isfile(tmpLblPath):
                    raise MonaiLocalError(f"Не удалось сохранить NIfTI-маску в {tmpLblPath}")
            except MonaiLocalError:
                raise
            except Exception as export_exc:
                raise MonaiLocalError(f"Не удалось экспортировать NIfTI-маску: {export_exc}") from export_exc

            params = {
                "client_id": "koleni-slicer",
                "label_info": [{"name": stName, "idx": 1}, {"name": gtName, "idx": 2}],
            }
            resp = client.upload_label(
                imageId,
                tmpLblPath,
                tag="final",
                params=params,
                upload_filename=f"{safeUploadBase}.nii.gz",
            )

            try:
                info = client.info(timeout=2.0)
                self._updateMonaiStrategiesAndStatus(info, extraPrefix=f"✅ Сохранено «{imageId}»")
            except Exception:
                self.monaiStatusLabel.setText(f"✅ Разметка «{imageId}» сохранена в MONAI Label ({resp.get('label', imageId)})")
                self.monaiStatusLabel.setStyleSheet("color: #10B981; font-weight: bold;")

            slicer.util.showStatusMessage(f"MONAI Label: маска для «{imageId}» сохранена", 5000)
            return True
        except (MonaiLocalError, RuntimeError) as exc:
            self._reportMonaiError(
                monaiUrl, exc, showDialog=interactive, actionLabel="Сохранить", isServerError=False
            )
            return False
        except (
            urllib.error.URLError,
            urllib.error.HTTPError,
            http.client.HTTPException,
            ConnectionRefusedError,
            TimeoutError,
            OSError,
            json.JSONDecodeError,
            MonaiLabelError,
        ) as exc:
            self._reportMonaiError(
                monaiUrl, exc, showDialog=interactive, actionLabel="Сохранить", isServerError=True
            )
            return False
        finally:
            qt.QApplication.restoreOverrideCursor()
            if labelmapNode is not None:
                try:
                    slicer.mrmlScene.RemoveNode(labelmapNode)
                except Exception:
                    pass
            shutil.rmtree(tmpDir, ignore_errors=True)

    # --- SAM2 Server & Propagation Workflow (R2) ---

    def onPromptModeChanged(self, idx):
        mode = self.promptModeCombo.itemData(idx)
        if mode == "mask":
            self.threshStSpin.setValue(3.0)
            self.threshGtSpin.setValue(3.5)
        else:
            self.threshStSpin.setValue(5.0)
            self.threshGtSpin.setValue(5.0)

    def onPingServer(self):
        url = self.serverUrlEdit.text.strip().rstrip("/")
        ok, info = self.logic.checkServerHealth(url)
        if ok:
            self.serverStatusLabel.setText(f"✅ Онлайн: {info.get('gpu_name', 'GPU')} ({info.get('model')})")
            self.serverStatusLabel.setStyleSheet("color: #10B981; font-weight: bold;")
        else:
            self.serverStatusLabel.setText(f"⚠️ Сервер не отвечает ({info}). Нажмите «Запустить сервер».")
            self.serverStatusLabel.setStyleSheet("color: #D97706; font-weight: bold;")

    def onStartServer(self):
        if not os.path.exists(VENV_PYTHON) or not os.path.exists(SERVER_SCRIPT):
            slicer.util.errorDisplay(f"Не найден venv или скрипт сервера:\n{VENV_PYTHON}\n{SERVER_SCRIPT}")
            return
        self.serverStatusLabel.setText("⏳ Запускаю GPU-сервер SAM2.1-Small (~5–8 сек загрузки весов)...")
        slicer.app.processEvents()
        creationflags = getattr(subprocess, "CREATE_NEW_CONSOLE", 0)
        subprocess.Popen([VENV_PYTHON, SERVER_SCRIPT, "--port", "8001"], creationflags=creationflags)
        qt.QTimer.singleShot(6500, self.onPingServer)

    def onMarkCurrentRedSlice(self):
        volNode = self.volumeSelector.currentNode()
        if not volNode:
            self.onAutoDetectNodes()
            volNode = self.volumeSelector.currentNode()
        if not volNode:
            return
        zIdx = self.logic.getCurrentRedSliceIndex(volNode)
        if zIdx is not None:
            self.markedSlices.add(int(zIdx))
            sortedZ = sorted(list(self.markedSlices))
            self.markedSlicesLabel.setText(f"Опорные срезы ★ (только они): {sortedZ}")
            slicer.util.showStatusMessage(f"KOLENI SAM2: добавлен опорный срез z={zIdx} -> {sortedZ}", 3000)

    def onClearMarkedSlices(self):
        self.markedSlices.clear()
        self._lastCleanPrompt = None
        self.markedSlicesLabel.setText("Опорные срезы: авто (все нарисованные срезы)")

    def _saveSegmentEditorUndoState(self):
        if self.segmentEditorWidget is not None:
            try:
                self.segmentEditorWidget.saveStateForUndo()
            except Exception:
                pass

    def onClearSegments(self):
        segNode = self.segSelector.currentNode()
        volNode = self.volumeSelector.currentNode()
        if not (segNode and volNode):
            return
        stName = self.stNameEdit.text.strip() or "ST"
        gtName = self.gtNameEdit.text.strip() or "GT"
        stId, gtId = self.logic.ensureTendonSegments(segNode, volNode, stName, gtName)
        self._saveSegmentEditorUndoState()
        shape_zyx = slicer.util.arrayFromVolume(volNode).shape
        zeros = np.zeros(shape_zyx, dtype=np.uint8)
        self.logic.writeSegmentArray(zeros, segNode, stId, volNode)
        self.logic.writeSegmentArray(zeros, segNode, gtId, volNode)
        self.onClearMarkedSlices()
        self.telemetryLabel.setText("Сегменты ST и GT очищены. Разметьте 1–3 среза и нажмите Ctrl+Shift+S.")

    def onUndo(self):
        if not self._lastUndo:
            return
        segNodeId, stId, gtId, stArr, gtArr, volNodeId = self._lastUndo
        segNode = slicer.mrmlScene.GetNodeByID(segNodeId)
        volNode = slicer.mrmlScene.GetNodeByID(volNodeId)
        if segNode and volNode:
            self._saveSegmentEditorUndoState()
            self.logic.writeSegmentArray(stArr, segNode, stId, volNode)
            self.logic.writeSegmentArray(gtArr, segNode, gtId, volNode)
            self.telemetryLabel.setText("↺ Последняя 3D-пропагация отменена.")
            self.undoBtn.setEnabled(False)

    def onPropagate(self):
        self.onAutoDetectNodes(onlyIfEmpty=True)
        volNode = self.volumeSelector.currentNode()
        segNode = self.segSelector.currentNode()
        if not (volNode and segNode):
            slicer.util.errorDisplay("Выберите МРТ том и узел Segmentation.")
            return

        url = self.serverUrlEdit.text.strip().rstrip("/")
        ok, _ = self.logic.checkServerHealth(url)
        if not ok:
            self.telemetryLabel.setText("⏳ Сервер не был запущен — запускаю автоматически, подождите ~7 сек...")
            self.onStartServer()
            return

        stName = self.stNameEdit.text.strip() or "ST"
        gtName = self.gtNameEdit.text.strip() or "GT"
        stId, gtId = self.logic.ensureTendonSegments(segNode, volNode, stName, gtName)

        stArr = self.logic.readSegmentArray(segNode, stId, volNode)
        gtArr = self.logic.readSegmentArray(segNode, gtId, volNode)

        stActiveZ = int((stArr > 0).any(axis=(1, 2)).sum())
        gtActiveZ = int((gtArr > 0).any(axis=(1, 2)).sum())

        activeAnchors = set(self.markedSlices)
        if not activeAnchors and max(stActiveZ, gtActiveZ) > 10:
            if (
                self._lastCleanPrompt is not None
                and self._lastCleanPrompt[0] == volNode.GetID()
                and self._lastCleanPrompt[1] == segNode.GetID()
            ):
                activeAnchors = set(self._lastCleanPrompt[2])
            else:
                if not slicer.util.confirmYesNoDisplay(
                    f"В сегментации уже заполнено {max(stActiveZ, gtActiveZ)} срезов.\n\n"
                    "Если это старая авторазметка, отметьте 1–3 исправленных среза кнопкой ★ (Ctrl+Shift+A), "
                    "иначе все старые срезы будут считаться эталонными.\n\n"
                    "Продолжить со всеми текущими срезами?"
                ):
                    return

        prompt_zyx = np.zeros_like(stArr, dtype=np.uint8)
        if activeAnchors:
            for z in activeAnchors:
                if 0 <= z < prompt_zyx.shape[0]:
                    prompt_zyx[z][stArr[z] > 0] = 1
                    prompt_zyx[z][gtArr[z] > 0] = 2
        else:
            prompt_zyx[stArr > 0] = 1
            prompt_zyx[gtArr > 0] = 2
            autoZ = set(int(z) for z in np.where((prompt_zyx > 0).any(axis=(1, 2)))[0])
            if len(autoZ) <= 10:
                self._lastCleanPrompt = (volNode.GetID(), segNode.GetID(), autoZ)

        if not (prompt_zyx > 0).any():
            slicer.util.warningDisplay("Сначала нарисуйте ST и/или GT хотя бы на 1 срезе во встроенном Segment Editor!")
            return

        # Save Undo snapshot (both widget-level and SegmentEditor-level)
        self._lastUndo = (segNode.GetID(), stId, gtId, stArr.copy(), gtArr.copy(), volNode.GetID())
        self.undoBtn.setEnabled(True)

        qt.QApplication.setOverrideCursor(qt.Qt.WaitCursor)
        self.telemetryLabel.setText("⏳ Выполняется 3D-пропагация SAM2.1-Small на GPU...")
        slicer.app.processEvents()
        try:
            pred_zyx, meta = self.logic.runRemotePropagation(
                serverUrl=url,
                volNode=volNode,
                prompt_zyx=prompt_zyx,
                promptType=str(self.promptModeCombo.itemData(self.promptModeCombo.currentIndex)),
                threshSt=float(self.threshStSpin.value),
                threshGt=float(self.threshGtSpin.value),
                preserveAnchors=bool(self.preserveAnchorsCheck.checked),
            )
            self._saveSegmentEditorUndoState()
            if (prompt_zyx == 1).any():
                self.logic.writeSegmentArray((pred_zyx == 1).astype(np.uint8), segNode, stId, volNode)
            if (prompt_zyx == 2).any():
                self.logic.writeSegmentArray((pred_zyx == 2).astype(np.uint8), segNode, gtId, volNode)

            tel = meta.get("telemetry", {})
            stT = tel.get("ST", {})
            gtT = tel.get("GT", {})
            anc = meta.get("anchors", {})
            cacheTag = " (мгновенно из кэша логитов)" if meta.get("cache_hit") else ""
            msg = (
                f"✅ Готово за {meta.get('elapsed_sec')} сек{cacheTag} | Опорные срезы: {anc}\n"
                f"• ST: {stT.get('active_slices', 0)} срезов | S = {stT.get('mean_area_mm2', 0)} мм² | Калибр 4×ST ≈ {stT.get('diam_4x_mm', 0)} мм\n"
                f"• GT: {gtT.get('active_slices', 0)} срезов | S = {gtT.get('mean_area_mm2', 0)} мм²"
            )
            self.telemetryLabel.setText(msg)
            slicer.util.showStatusMessage(f"KOLENI SAM2: 3D готово за {meta.get('elapsed_sec')}с (4xST ≈ {stT.get('diam_4x_mm', 0)} мм)", 5000)
        except Exception as exc:
            self.telemetryLabel.setText(f"❌ Ошибка: {exc}")
            slicer.util.errorDisplay(f"Ошибка 3D-пропагации:\n{exc}")
        finally:
            qt.QApplication.restoreOverrideCursor()


class KoleniSAM2Logic(ScriptedLoadableModuleLogic):
    def checkServerHealth(self, serverUrl: str) -> tuple[bool, dict | str]:
        try:
            req = urllib.request.urlopen(f"{serverUrl}/health", timeout=1.5)
            return True, json.loads(req.read().decode("utf-8"))
        except Exception as exc:
            return False, str(exc)

    def getSegmentEditorNode(self):
        """Return or create the shared SegmentEditor singleton parameter node."""
        node = slicer.mrmlScene.GetSingletonNode("SegmentEditor", "vtkMRMLSegmentEditorNode")
        if node is None:
            node = slicer.mrmlScene.CreateNodeByClass("vtkMRMLSegmentEditorNode")
            node.UnRegister(None)
            node.SetSingletonTag("SegmentEditor")
            node = slicer.mrmlScene.AddNode(node)
        return node

    def ensureTendonSegments(self, segNode, volNode, stName="ST", gtName="GT") -> tuple[str, str]:
        segNode.CreateDefaultDisplayNodes()
        segNode.SetReferenceImageGeometryParameterFromVolumeNode(volNode)
        seg = segNode.GetSegmentation()

        stId = seg.GetSegmentIdBySegmentName(stName)
        if not stId:
            stId = seg.AddEmptySegment(stName, stName, [0.0, 0.88, 0.43])

        gtId = seg.GetSegmentIdBySegmentName(gtName)
        if not gtId:
            gtId = seg.AddEmptySegment(gtName, gtName, [0.24, 0.58, 1.0])

        return stId, gtId

    def readSegmentArray(self, segNode, segmentId: str, volNode) -> np.ndarray:
        """Read segment binary labelmap aligned 1:1 with volNode's (Z, Y, X) voxel grid."""
        try:
            arr = slicer.util.arrayFromSegmentBinaryLabelmap(segNode, segmentId, volNode)
            return (arr > 0).astype(np.uint8)
        except TypeError:
            labelmapNode = slicer.mrmlScene.AddNewNodeByClass("vtkMRMLLabelMapVolumeNode")
            try:
                ids = vtk.vtkStringArray()
                ids.InsertNextValue(segmentId)
                slicer.modules.segmentations.logic().ExportSegmentsToLabelmapNode(segNode, ids, labelmapNode, volNode)
                return (slicer.util.arrayFromVolume(labelmapNode) > 0).astype(np.uint8).copy()
            finally:
                slicer.mrmlScene.RemoveNode(labelmapNode)

    def writeSegmentArray(self, arr_zyx: np.ndarray, segNode, segmentId: str, volNode) -> None:
        slicer.util.updateSegmentBinaryLabelmapFromArray(arr_zyx.astype(np.uint8), segNode, segmentId, volNode)

    def importLabelFileIntoSegments(self, labelFilePath: str, segNode, stId: str, gtId: str, volNode) -> None:
        """Resample a multi-label NIfTI onto volNode grid via SimpleITK NN and map 1->ST, 2->GT."""
        import SimpleITK as sitk
        import sitkUtils

        refSitk = sitkUtils.PullVolumeFromSlicer(volNode)
        lblSitk = sitk.ReadImage(labelFilePath)
        resSitk = sitk.Resample(lblSitk, refSitk, sitk.Transform(), sitk.sitkNearestNeighbor, 0)
        lblArr = sitk.GetArrayFromImage(resSitk)
        self.writeSegmentArray((lblArr == 1).astype(np.uint8), segNode, stId, volNode)
        self.writeSegmentArray((lblArr == 2).astype(np.uint8), segNode, gtId, volNode)

    def getCurrentRedSliceIndex(self, volNode) -> int | None:
        """Convert current Red slice viewer RAS offset into exact K (Z) slice index of volNode."""
        lm = slicer.app.layoutManager()
        if not lm:
            return None
        redWidget = lm.sliceWidget("Red")
        if not redWidget:
            return None
        sliceNode = redWidget.mrmlSliceNode()
        sliceToRAS = sliceNode.GetSliceToRAS()
        rasPt = [sliceToRAS.GetElement(0, 3), sliceToRAS.GetElement(1, 3), sliceToRAS.GetElement(2, 3), 1.0]

        rasToIjk = vtk.vtkMatrix4x4()
        volNode.GetRASToIJKMatrix(rasToIjk)
        ijkPt = [0.0, 0.0, 0.0, 1.0]
        rasToIjk.MultiplyPoint(rasPt, ijkPt)
        k = int(round(ijkPt[2]))
        num_k = slicer.util.arrayFromVolume(volNode).shape[0]
        return max(0, min(num_k - 1, k))

    def runRemotePropagation(
        self,
        serverUrl: str,
        volNode,
        prompt_zyx: np.ndarray,
        promptType: str = "mask",
        threshSt: float = 3.0,
        threshGt: float = 3.5,
        preserveAnchors: bool = True,
    ) -> tuple[np.ndarray, dict]:
        vol_zyx = slicer.util.arrayFromVolume(volNode).astype(np.float32)
        spacing_xyz = np.array(volNode.GetSpacing(), dtype=np.float64)
        cfg_json = json.dumps(
            {
                "prompt_type": promptType,
                "thresh_st": threshSt,
                "thresh_gt": threshGt,
                "preserve_anchors": preserveAnchors,
            }
        )

        buf = io.BytesIO()
        np.savez(buf, vol=vol_zyx, prompt=prompt_zyx.astype(np.uint8), spacing_xyz=spacing_xyz, config_json=np.array(cfg_json))
        payload = buf.getvalue()

        req = urllib.request.Request(
            f"{serverUrl}/propagate_npz",
            data=payload,
            headers={"Content-Type": "application/octet-stream"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=240) as resp:
                resp_bytes = resp.read()
        except urllib.error.HTTPError as e:
            err_body = e.read().decode("utf-8", errors="ignore")
            raise RuntimeError(f"HTTP {e.code}: {err_body}") from e

        out_npz = np.load(io.BytesIO(resp_bytes), allow_pickle=False)
        pred_zyx = out_npz["pred"].astype(np.uint8)
        meta = json.loads(str(out_npz["meta_json"]))
        return pred_zyx, meta
