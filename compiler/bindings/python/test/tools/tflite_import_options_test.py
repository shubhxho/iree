# Copyright 2026 The IREE Authors
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Tests the TFLite import options without needing TensorFlow installed.

The `iree-import-tflite` entry point is replaced by a stub that writes fixed
bytes, so these tests only cover how `compile_file` handles its temp files.
"""

import os
import sys
import tempfile
import types
import unittest
from unittest import mock

import iree.compiler.tools.tflite

_IMPORTER = "iree.tools.tflite.scripts.iree_import_tflite"
_FAKE_BYTECODE = b"fake tosa bytecode"


def _fake_tflite_to_tosa(
    flatbuffer, bytecode, ordered_input_arrays, ordered_output_arrays
):
    with open(bytecode, "wb") as f:
        f.write(_FAKE_BYTECODE)


class TfliteImportOptionsTest(unittest.TestCase):
    def setUp(self):
        main = types.ModuleType(f"{_IMPORTER}.__main__")
        main.tflite_to_tosa = _fake_tflite_to_tosa
        package = types.ModuleType(_IMPORTER)
        package.__main__ = main
        modules = mock.patch.dict(
            sys.modules, {_IMPORTER: package, f"{_IMPORTER}.__main__": main}
        )
        modules.start()
        self.addCleanup(modules.stop)
        environ = mock.patch.dict(os.environ)
        environ.start()
        self.addCleanup(environ.stop)
        os.environ.pop("IREE_SAVE_TEMPS", None)
        tmpdir = tempfile.TemporaryDirectory()
        self.addCleanup(tmpdir.cleanup)
        self.tmpdir = tmpdir.name

    def _read(self, path):
        with open(path, "rb") as f:
            return f.read()

    def testSaveTempIreeInput(self):
        path = os.path.join(self.tmpdir, "import.mlirbc")
        output = iree.compiler.tools.tflite.compile_file(
            "model.tflite", import_only=True, save_temp_iree_input=path
        )
        self.assertEqual(output, _FAKE_BYTECODE)
        self.assertEqual(self._read(path), _FAKE_BYTECODE)

    def testSaveTempTflInputIsDeprecatedAlias(self):
        path = os.path.join(self.tmpdir, "import.mlirbc")
        with self.assertWarns(DeprecationWarning):
            iree.compiler.tools.tflite.compile_file(
                "model.tflite", import_only=True, save_temp_tfl_input=path
            )
        self.assertEqual(self._read(path), _FAKE_BYTECODE)

    def testRetainedImportIsSavedAsBytecode(self):
        save_temps = os.path.join(self.tmpdir, "temps")
        os.environ["IREE_SAVE_TEMPS"] = save_temps
        path = os.path.join(self.tmpdir, "import.mlirbc")
        iree.compiler.tools.tflite.compile_file(
            "model.tflite", import_only=True, save_temp_iree_input=path
        )
        self.assertEqual(os.listdir(save_temps), ["tfl-iree-input.mlirbc"])
        self.assertEqual(self._read(path), _FAKE_BYTECODE)


if __name__ == "__main__":
    unittest.main()
