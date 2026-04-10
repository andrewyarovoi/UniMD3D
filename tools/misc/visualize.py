import numpy as np
import pyvista as pv
from scipy.spatial.transform import Rotation as R
from matplotlib import cm

class PointCloudViewer:
    def __init__(self, 
                 xyz, 
                 intensity=None,
                 ambient=None,
                 velocity=None, 
                 color=None, 
                 normal=None, 
                 label=None,
                 instance=None,
                 predicted_labels=None,
                 box=None,
                 label_names=None,
                 show_ignored=True):
        # Broadcast label if needed
        if label is not None and label.shape[0] != xyz.shape[0]:
            label = np.broadcast_to(label, (xyz.shape[0], 1))

        # Handle ignored points
        self.show_ignored = show_ignored
        if label is None or show_ignored:
            self.ignored_mask = np.ones(xyz.shape[0], dtype=bool)
        else:
            ignore_idx = len(label_names) if label_names is not None else int(np.max(label))
            self.ignored_mask = (label.flatten() != ignore_idx)

        self.xyz = xyz[self.ignored_mask, :] if xyz is not None else None
        self.intensity = intensity[self.ignored_mask, :] if intensity is not None else None
        self.ambient = ambient[self.ignored_mask, :] if ambient is not None else None
        self.velocity = velocity[self.ignored_mask, :] if velocity is not None else None
        self.color = color[self.ignored_mask, :] if color is not None else None
        self.normal = normal[self.ignored_mask, :] if normal is not None else None
        self.label = label[self.ignored_mask, :] if label is not None else None
        self.instance = instance[self.ignored_mask, :] if instance is not None else None
        self.predicted_labels = predicted_labels[self.ignored_mask, :] if predicted_labels is not None else None
        self.box = box
        self.boxes_shown = True

        self.label_names = label_names
        if self.label_names is not None:
            self.label_names.append("ignored")

        self.active_field = None
        self.plotter = pv.Plotter()
        self.cloud = pv.PolyData(xyz[self.ignored_mask, :])

        # Add point data
        if intensity is not None:
            self.cloud.point_data["intensity"] = self.intensity
        if ambient is not None:
            self.cloud.point_data["ambient"] = self.ambient
        if velocity is not None:
            self.cloud.point_data["velocity"] = self.velocity
        if color is not None:
            self.cloud.point_data["rgb"] = self.color
        if normal is not None:
            self.cloud.point_data["normals"] = self.normal
        if label is not None:
            self.cloud.point_data["labels"] = self.label
        if predicted_labels is not None:
            self.cloud.point_data["predicted_labels"] = self.predicted_labels
        if instance is not None:
            self.cloud.point_data["instance"] = self.instance

        # Add main instructions text
        self.update_text("Controls: X=points, V=velocity, I=intensity, C=colors, N=normals, B=boxes, S=instance, O=predicted_labels, Q=quit", "instructions", position="lower_left")

        self.add_boxes()

        # Keyboard shortcuts
        self.plotter.add_key_event("c", self.show_color)
        self.plotter.add_key_event("i", self.show_intensity)
        self.plotter.add_key_event("a", self.show_ambient)
        self.plotter.add_key_event("v", self.show_velocity)
        self.plotter.add_key_event("n", self.show_normals)
        self.plotter.add_key_event("x", self.show_points)
        self.plotter.add_key_event("l", self.show_labels)
        self.plotter.add_key_event("o", self.show_predicted_labels)
        self.plotter.add_key_event("s", self.show_instances)
        self.plotter.add_key_event("b", self.toggle_boxes)
        self.plotter.add_key_event("q", self.cleanup)

        # Initial view
        if intensity is not None:
            self.show_intensity()
        elif ambient is not None:
            self.show_ambient()
        elif color is not None:
            self.show_color()
        elif velocity is not None:
            self.show_velocity()
        elif normal is not None:
            self.show_normals()
        elif label is not None:
            self.show_labels()
        elif predicted_labels is not None:
            self.show_predicted_labels()
        elif instance is not None:
            self.show_instances()
        else:
            self.show_points()

        self.plotter.enable_point_picking(
            callback=self.on_point_pick, 
            use_picker=True, 
            show_message=False, 
            show_point=True
        )

        self.plotter.show()
    
    def __del__(self):
        self.plotter.close()

    def update_text(self, text, name="point_info", position="upper_left", font_size=8):
        """Removes existing text actor with the same name and adds new text."""
        self.plotter.remove_actor(name, render=False)
        self.plotter.add_text(text, position=position, font_size=font_size, name=name)
        self.plotter.render()

    def on_point_pick(self, picked_point, picker=None):
        """Callback when a point is picked in the plot."""
        if picked_point is None:
            return

        idx = np.argmin(np.linalg.norm(self.xyz - picked_point, axis=1))
        xyz = self.xyz[idx]

        info = f"XYZ: {xyz.round(3)}"
        if self.active_field and self.active_field in self.cloud.point_data:
            value = self.cloud.point_data[self.active_field][idx]

            if (self.active_field == "labels" or self.active_field == "predicted_labels") and self.label_names is not None:
                label_name = self.label_names[int(value)]
                info += f"\nActive field: {self.active_field} = {value} ({label_name})"
            else:
                info += f"\nActive field: {self.active_field} = {value}"
        else:
            info += "\nActive field: None"

        self.update_text(info, name="point_info")

    def reset_plotter(self):
        self.plotter.clear()
        self.add_boxes()
        # Keep instructions text
        self.update_text("Controls: X=points, V=velocity, I=intensity, C=colors, N=normals, B=boxes, Q=quit", "instructions", position="lower_left")

    # View functions
    def show_color(self):
        self._show_field("rgb", "View: RGB colors", rgb=True)

    def show_intensity(self):
        self._show_field("intensity", "View: Intensity", cmap="viridis")

    def show_ambient(self):
        self._show_field("ambient", "View: Ambient", cmap="viridis")

    def show_velocity(self):
        self._show_field("velocity", "View: Velocity", cmap="viridis")

    def show_labels(self):
        self._show_field("labels", "View: Labels", cmap="rainbow")
    
    def show_predicted_labels(self):
        self._show_field("predicted_labels", "View: Predicted Labels", cmap="rainbow")

    def show_instances(self):
        self._show_field("instance", "View: Instances", cmap="rainbow")

    def show_normals(self):
        self.active_field = "normals"
        self.reset_plotter()
        if self.normal is not None:
            self.plotter.add_arrows(self.xyz, self.normal, mag=0.05, color="red")
            self.update_text("View: Normals")
        else:
            self.update_text("No normals available")

    def show_points(self):
        self.active_field = None
        self.reset_plotter()
        self.plotter.add_points(self.cloud, color="grey", point_size=2)
        self.plotter.reset_camera()

    def _show_field(self, field_name, view_name, cmap=None, rgb=False):
        self.active_field = field_name
        self.reset_plotter()
        
        # Map PolyData keys to object attributes
        field_attr_map = {
            "rgb": "color",
            "intensity": "intensity",
            "ambient": "ambient",
            "velocity": "velocity",
            "labels": "label",
            "normals": "normal",
            "instance": "instance",
            "predicted_labels": "predicted_labels"
        }
        
        attr_name = field_attr_map.get(field_name)
        data = getattr(self, attr_name, None)

        if data is not None:
            kwargs = {"point_size": 2}
            if rgb:
                kwargs["rgb"] = True
                kwargs["scalars"] = field_name
            elif cmap:
                kwargs["scalars"] = field_name
                kwargs["cmap"] = cmap
            self.plotter.add_points(self.cloud, **kwargs)
            self.update_text(view_name)
        else:
            self.update_text(f"No {field_name} available")

    def add_boxes(self):
        if self.box is None:
            return
        
        self.boxes_actors = []
        cmap = cm.get_cmap('viridis')
        for row in self.box:
            centroid = row[4:7]
            size = row[7:10]
            label = row[10]
            quat = row[0:4]

            half = size / 2
            bounds = (-half[0], half[0], -half[1], half[1], -half[2], half[2])
            box = pv.Box(bounds=bounds)
            rot_mat = R.from_quat(quat).as_matrix()
            box.points = (rot_mat @ box.points.T).T + centroid
            edges = box.extract_feature_edges()
            scalar_value = (label % 20) / 20
            rgba = cmap(scalar_value)
            color = tuple((np.array(rgba[:3]) * 255).astype(int))
            self.boxes_actors.append(self.plotter.add_mesh(
                edges, 
                color=color, 
                line_width=3, 
                name=f"bbox-{len(self.boxes_actors)}"))
        
        self.update_visibility()

    def update_visibility(self):
        if self.box is not None:
            for actor in self.boxes_actors:
                actor.SetVisibility(self.boxes_shown)
            self.plotter.render()

    def toggle_boxes(self):
        if self.box is not None:
            self.boxes_shown = not self.boxes_shown
            self.update_visibility()

    def cleanup(self):
        del self
