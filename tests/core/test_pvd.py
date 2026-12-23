"""test_pvd.py — PVD / VTK 输出测试。"""

from __future__ import annotations

from visualization_tool.PVD import PVDWriter


class TestPVDWriterInit:
    """PVDWriter 初始化。"""

    def test_pvd_writer_init(self, tmp_output):
        writer = PVDWriter(
            path=str(tmp_output),
            name="lbm_result",
        )
        assert writer is not None
        assert writer.name == "lbm_result"

    def test_output_dir_created(self, tmp_output):
        PVDWriter(path=str(tmp_output), name="test")
        assert tmp_output.exists()


class TestPVDWriterSingleStep:
    """单步 PVD 写入（addVTK）。"""

    def test_add_vtk(self, tmp_output):
        writer = PVDWriter(path=str(tmp_output), name="step0")
        writer.addVTK(time=0.0, filename="step0_0.vtu")
        assert len(writer.file_infos) == 1
        assert writer.file_infos[0] == (0.0, "step0_0.vtu")

    def test_write_pvd(self, tmp_output):
        writer = PVDWriter(path=str(tmp_output), name="series")
        writer.addVTK(time=0.0, filename="series_0.vtu")
        writer.writePVD()
        pvd_file = tmp_output / "series.pvd"
        assert pvd_file.exists(), f"PVD 文件未生成: {pvd_file}"


class TestPVDTimeSeries:
    """时间序列 PVD。"""

    def test_pvd_increments_step(self, tmp_output):
        writer = PVDWriter(path=str(tmp_output), name="series")
        writer.addVTK(time=0.0, filename="series_0.vtu")
        writer.addVTK(time=0.001, filename="series_1.vtu")
        writer.addVTK(time=0.002, filename="series_2.vtu")
        assert len(writer.file_infos) == 3
        writer.writePVD()
        pvd_file = tmp_output / "series.pvd"
        assert pvd_file.exists()


class TestPVDReader:
    """PVD 读取工具。"""

    def test_pvd_writer_importable(self):
        from visualization_tool import PVD as pvd_module

        assert hasattr(pvd_module, "PVDWriter")

    def test_pv_viewer_importable(self):
        from visualization_tool import PvViewer

        assert callable(PvViewer)


class TestPVDResume:
    """续算场景：既有时间序列的恢复与去重 。"""

    def test_add_vtk_dedup(self, tmp_output):
        """完全相同的 (time, file) 条目幂等 — 续算首步会重复登记。"""
        writer = PVDWriter(path=str(tmp_output), name="series")
        writer.addVTK(time=0.0, filename="series_0.vtu")
        writer.addVTK(time=0.0, filename="series_0.vtu")
        assert len(writer.file_infos) == 1

    def test_load_existing_merges_prior_series(self, tmp_output):
        """新会话 load_existing 恢复崩溃前条目，续写后集合完整。"""
        first = PVDWriter(path=str(tmp_output), name="series")
        first.addVTK(time=0.0, filename="series_0.vtu")
        first.addVTK(time=0.001, filename="series_1.vtu")
        first.writePVD()

        second = PVDWriter(path=str(tmp_output), name="series")
        assert second.load_existing() == 2
        second.addVTK(time=0.002, filename="series_2.vtu")
        second.addVTK(time=0.001, filename="series_1.vtu")  # 重启重导同一步 → 幂等
        second.writePVD()

        import xml.etree.ElementTree as ET

        root = ET.parse(str(tmp_output / "series.pvd")).getroot()
        datasets = root.findall(".//DataSet")
        assert len(datasets) == 3

    def test_load_existing_missing_file(self, tmp_output):
        writer = PVDWriter(path=str(tmp_output), name="fresh")
        assert writer.load_existing() == 0

    def test_load_existing_corrupt_file(self, tmp_output):
        """损坏的 pvd 不应中断仿真：告警并从空表开始。"""
        (tmp_output / "broken.pvd").write_text("<VTKFile><Collection", encoding="utf8")
        writer = PVDWriter(path=str(tmp_output), name="broken")
        assert writer.load_existing() == 0
