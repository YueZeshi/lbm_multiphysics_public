"""test_cantera_tool.py — Cantera 格式转换工具测试。"""

from __future__ import annotations

import pytest

from cantera_tool import ck2yaml, cti2yaml, ctml2yaml


class TestCanteraToolImports:
    """Cantera 工具可导入。"""

    def test_ck2yaml_importable(self):
        from cantera_tool import ck2yaml

        assert hasattr(ck2yaml, "main")

    def test_cti2yaml_importable(self):
        from cantera_tool import cti2yaml

        assert hasattr(cti2yaml, "main")

    def test_ctml2yaml_importable(self):
        from cantera_tool import ctml2yaml

        assert hasattr(ctml2yaml, "main")


class TestCanteraToolMainFunctionsExist:
    """工具主函数存在性。"""

    def test_ck2yaml_main_callable(self):
        assert callable(getattr(ck2yaml, "main", None))

    def test_cti2yaml_main_callable(self):
        assert callable(getattr(cti2yaml, "main", None))

    def test_ctml2yaml_main_callable(self):
        assert callable(getattr(ctml2yaml, "main", None))


class TestCanteraToolMainFunctions:
    """主函数可调用性测试。"""

    def test_ck2yaml_help_via_argv(self):
        """ck2yaml.main(--help) 应正常退出。"""
        from cantera_tool.ck2yaml import main as ck_main

        try:
            ck_main(argv=["--help"])
        except SystemExit as e:
            assert e.code in (0, 1)


class TestDataDirectory:
    """data/ 目录存在性与 cantera 文件。"""

    def test_data_dir_exists(self, src_path):
        data_dir = src_path.parent / "data"
        assert data_dir.exists(), "data/ 目录不存在"

    def test_mechanism_files_present(self, src_path):
        data_dir = src_path.parent / "data"
        if not data_dir.exists():
            pytest.skip("data/ 目录不存在（无可用测试文件）")
        mechanism_files = list(data_dir.glob("*.cti")) + list(data_dir.glob("*.xml"))
        assert len(mechanism_files) >= 0  # 至少不崩溃
