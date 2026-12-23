"""Simple-geometry STL generator (formerly STL.StlGenerator); needs cadquery."""

import logging
import os


class StlGenerator:
    """Simple-geometry STL generator."""

    def __init__(self, logger: logging.Logger | None = None):
        if logger:
            self.logger = logger
        else:
            self.logger = logging.Logger("default")
        self.stl_repo = os.path.join(os.path.dirname(os.path.abspath(__file__)), "stl_repo")
        if not os.path.exists(self.stl_repo):
            os.mkdir(self.stl_repo)

    def _import_cadquery(self):
        """Import cadquery, raising ImportError with a clear message if missing."""
        try:
            import cadquery as cq

            return cq
        except ImportError:
            self.logger.error(
                "cadquery is required to generate STL files. Install it with: pip install cadquery"
            )
            raise

    def _import_pyvista(self):
        """Import pyvista, raising ImportError with a clear message if missing."""
        try:
            import pyvista as pv

            return pv
        except ImportError:
            self.logger.error(
                "pyvista is required for STL voxelization. Install it with: pip install pyvista"
            )
            raise

    def create_sphere(self):
        """Unit sphere STL (radius 0.5 at the origin); reused when already on disk."""
        path = os.path.join(self.stl_repo, "sphere.stl")
        if not os.path.exists(path):
            cq = self._import_cadquery()
            self.logger.info("Unit sphere creating...")
            sphere = cq.Workplane("XY").sphere(radius=0.5)
            cq.exporters.export(sphere, path)
            self.logger.info("Unit sphere created.")
        else:
            self.logger.info("Unit sphere found.")
        return path

    def create_cylinder(self):
        """Unit cylinder STL (radius 0.5, height 1.0, centred); reused when on disk."""
        path = os.path.join(self.stl_repo, "cylinder.stl")
        if not os.path.exists(path):
            cq = self._import_cadquery()
            self.logger.info("Unit cylinder creating...")
            cylinder = cq.Workplane("XY").cylinder(height=1, radius=0.5)
            cq.exporters.export(cylinder, path)
            self.logger.info("Unit cylinder created.")
        else:
            self.logger.info("Unit cylinder found.")
        return path

    def create_box(self):
        """Unit cube STL (edge 1.0, centred, covering [-0.5, 0.5]^3); reused when on disk."""
        path = os.path.join(self.stl_repo, "box.stl")
        if not os.path.exists(path):
            cq = self._import_cadquery()
            self.logger.info("Unit box creating...")
            box = cq.Workplane("XY").box(1, 1, 1)
            cq.exporters.export(box, path)
            self.logger.info("Unit box created.")
        else:
            self.logger.info("Unit box found.")
        return path

    def create_cone(self):
        """Unit cone STL (base radius ~0.5, height 1.0, geometric centre at the origin)."""
        path = os.path.join(self.stl_repo, "cone.stl")
        if not os.path.exists(path):
            cq = self._import_cadquery()
            self.logger.info("Unit cone creating...")
            cone = (
                cq.Workplane("XZ")
                .moveTo(0, -0.5)
                .lineTo(0.5, -0.5)
                .lineTo(0, 0.5)
                .close()
                .revolve(360, (0, 0), (0, 1))
            )
            cq.exporters.export(cone, path)
            self.logger.info("Unit cone created.")
        else:
            self.logger.info("Unit cone found.")
        return path
