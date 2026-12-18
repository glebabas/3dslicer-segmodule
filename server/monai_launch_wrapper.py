"""Launch MONAI Label server with pydicom 3.x compatibility shim for pydicom-seg 0.4.1.

Avoids downgrading pydicom 3.0.2 in C:\\Users\\gleb1\\monai\\venv (used by koleni_web).
"""

import sys
import pydicom.uid

# pydicom 3.x moved SOP class UIDs from pydicom._storage_sopclass_uids -> pydicom.uid
if "pydicom._storage_sopclass_uids" not in sys.modules:
    sys.modules["pydicom._storage_sopclass_uids"] = pydicom.uid

from monailabel.main import Main

if __name__ == "__main__":
    Main().run()
