"""ImGui panels plus the existing GLFW/Trackball approach.

The left panel creates objects; the right panel edits the selected object.
Mouse drags started over the canvas control the camera, never the GUI.
"""
from pathlib import Path
import math
import random
import glfw
import imgui
import numpy as np
from PIL import Image
import OpenGL.GL as GL
from imgui.integrations.glfw import GlfwRenderer
from cglibs.cglibs.viewer import TrackballViewer
from cglibs.cglibs.transform import Trackball, perspective, ortho
from cglibs.cglibs.shading import MODES, FLAT, GOURAUD, PHONG, TEXTURE, WIREFRAME, INTERP
from .geometry import import_model
from .scene import SceneObject, Node
from .rendering import Renderer, Texture, ROOT


def choose_file(kind):
    """Optional native chooser. Path fields remain usable without Tk installed."""
    import tkinter as tk
    from tkinter import filedialog
    root = tk.Tk(); root.withdraw()
    try:
        root.attributes('-topmost', True)
        types = [('3D meshes', '*.obj *.ply')] if kind == 'model' else [('Images', '*.png *.jpg *.jpeg *.bmp *.tif *.tiff')]
        return filedialog.askopenfilename(parent=root, title=f'Choose {kind}', filetypes=types+[('All files', '*.*')])
    finally:
        root.destroy()


class AssignmentApp(TrackballViewer):
    LEFT = 300
    # The right inspector panel is not part of the current UI, so the canvas
    # should use that space instead of leaving an unused black strip.
    RIGHT = 0

    def __init__(self, visible=True):
        super().__init__(visible=visible)
        glfw.set_window_size_limits(self.win, 1040, 680, glfw.DONT_CARE, glfw.DONT_CARE)
        self.gui_context = imgui.create_context()
        imgui.get_io().ini_file_name = None
        imgui.style_colors_dark()
        style = imgui.get_style(); style.window_rounding = 5; style.frame_rounding = 4
        # We own callbacks and forward the keyboard/scroll events to ImGui.
        self.gui = GlfwRenderer(self.win, attach_callbacks=False)
        glfw.set_char_callback(self.win, self.gui.char_callback)
        self.renderer = Renderer()
        self.objects = []
        self.selected = -1
        self.model_path = str(ROOT/'assets/sample.obj')
        self.scene_model_path = str(ROOT/'assets/living_room_edited(1).obj')
        self.object_model_path = str(ROOT/'assets/tea_cup_High_poly.obj')
        self.texture_path = str(ROOT/'assets/checker.png')
        self.status = 'Ready. Add a model or texture, or use the dataset export to generate random scenes.'
        self.shape_index = 0
        self.prism_sides = 6
        self.is_error = False
        self.orthographic = False
        self.background = [.055, .070, .095]
        self.drag_button = None
        self.scroll_pending = 0.
        self.previous_buttons = [False, False]
        self.drag_mode = None
        self.object_drag_start = None
        self.object_position_start = None
        # Keep the camera usable even when the scene starts empty.
        self.trackball = Trackball(distance=8)
        self.focus = np.zeros(3)
        self.mouse = None
        self.dataset_dir = str(ROOT/'dataset')
        self.yolo_dir = str(ROOT/'dataset_yolo')
        self.segmentation_dir = str(ROOT/'dataset_segmentation')
        self.depth_dir = str(ROOT/'dataset_depth')
        self.dataset_count = 10
        self.dataset_seed = 7
        self.stable_scene = True
        self.keep_object_scale = True
        self.keep_object_rotation = True
        self.constrain_object_to_scene = True
        self.keep_object_position = True
        self.export_current_requested = False
        self.export_batch_requested = False

    def attempt(self, action):
        try:
            action()
            self.is_error = False
        except Exception as exc:
            self.status = f'{type(exc).__name__}: {exc}'
            self.is_error = True
            print(self.status)

    @property
    def active(self):
        return self.objects[self.selected] if 0 <= self.selected < len(self.objects) else None

    def add_object(self, obj):
        # Slightly offset added objects to make overlap easier to recognize.
        if obj.kind not in ('scene', 'object'):
            obj.position[0] = (len(self.objects) % 3)*.7
        self.objects.append(obj)
        self.selected = len(self.objects)-1
        self.status = f'Added {obj.name}. Use the object list to select it.'
        self.focus_selected()

    def remove_selected(self):
        if self.active is None:
            return
        obj = self.objects.pop(self.selected)
        if obj.texture:
            obj.texture.close()
        self.selected = min(self.selected, len(self.objects)-1)
        self.renderer.collect_unused(self.objects)
        self.status = f'Removed {obj.name}.'

    def clear_scene(self):
        for obj in self.objects:
            if obj.texture:
                obj.texture.close()
        self.objects.clear(); self.selected = -1
        self.renderer.collect_unused(self.objects)
        self.status = 'Scene cleared.'

    def focus_selected(self):
        obj = self.active
        self.trackball = Trackball(distance=8)
        self.focus = np.zeros(3)
        if obj:
            points = []
            for node, world in obj.root.walk(obj.matrix(), obj.time):
                # Bounds from transformed vertices also handle nonuniform scaling.
                p = node.mesh.positions @ world[:3, :3].T + world[:3, 3]
                points.extend([p.min(axis=0), p.max(axis=0)])
            if points:
                lo, hi = np.min(points, axis=0), np.max(points, axis=0)
                self.focus = (lo+hi)/2
                radius = max(np.linalg.norm(hi-lo)/2, .2)
                width, height = glfw.get_window_size(self.win)
                aspect = max((width-self.LEFT-self.RIGHT)/max(height-25, 1), .1)
                half_angle = min(math.radians(35)/2, math.atan(math.tan(math.radians(35)/2)*aspect))
                self.trackball.distance = radius/max(math.sin(half_angle), .01)*1.1

    def on_key(self, window, key, scancode, action, mods):
        if not hasattr(self, 'gui'):
            return
        self.gui.keyboard_callback(window, key, scancode, action, mods)
        if imgui.get_io().want_capture_keyboard or action != glfw.PRESS:
            return
        if key == glfw.KEY_ESCAPE:
            glfw.set_window_should_close(window, True)
        elif key == glfw.KEY_HOME:
            self.focus_selected()
        elif key == glfw.KEY_DELETE:
            self.remove_selected()
        elif self.active:
            modes = {glfw.KEY_F: FLAT, glfw.KEY_G: GOURAUD, glfw.KEY_P: PHONG,
                     glfw.KEY_T: TEXTURE, glfw.KEY_W: WIREFRAME, glfw.KEY_I: INTERP}
            if key in modes:
                self.active.mode = modes[key]
            elif key == glfw.KEY_SPACE:
                self.active.animate = not self.active.animate

    def on_mouse_move(self, window, x, y):
        # Read positions once per frame AFTER ImGui has determined input capture.
        pass

    def on_scroll(self, window, dx, dy):
        if hasattr(self, 'gui'):
            self.gui.scroll_callback(window, dx, dy)
            self.scroll_pending += dy

    def canvas_input(self):
        io = imgui.get_io()
        width, height = glfw.get_window_size(self.win)
        x, y = glfw.get_cursor_pos(self.win)
        inside = self.LEFT <= x < width-self.RIGHT and 25 <= y < height
        current = (x-self.LEFT, height-y)
        buttons = [glfw.get_mouse_button(self.win, k) == glfw.PRESS for k in (glfw.MOUSE_BUTTON_LEFT, glfw.MOUSE_BUTTON_RIGHT)]
        for k, down in enumerate(buttons):
            if down and not self.previous_buttons[k] and inside and not io.want_capture_mouse:
                self.drag_button = k
                self.mouse = current
                if k == 0 and self.active is not None and glfw.get_key(self.win, glfw.KEY_LEFT_SHIFT) == glfw.PRESS:
                    self.drag_mode = 'object'
                    self.object_drag_start = current
                    self.object_position_start = np.array(self.active.position, dtype=float)
                else:
                    self.drag_mode = 'camera'
        if self.drag_button is not None:
            if not buttons[self.drag_button]:
                self.drag_button = None
                self.drag_mode = None
            elif self.mouse is not None and inside and not io.want_capture_mouse:
                if self.drag_mode == 'object' and self.active is not None:
                    dx = current[0] - self.object_drag_start[0]
                    dy = current[1] - self.object_drag_start[1]
                    canvas_height = max(height - 25, 1)
                    if self.orthographic:
                        world_per_pixel = (2*self.trackball.distance*math.tan(math.radians(35)/2)) / canvas_height
                    else:
                        world_per_pixel = (2*self.trackball.distance*math.tan(math.radians(35)/2)) / canvas_height
                    camera_delta = np.array([dx*world_per_pixel, dy*world_per_pixel, 0.])
                    world_delta = self.trackball.matrix()[:3, :3].T @ camera_delta
                    self.active.position = list(self.object_position_start + world_delta)
                elif self.drag_button == 0:
                    self.trackball.drag(self.mouse, current, (width-self.LEFT-self.RIGHT, height-25))
                else:
                    self.trackball.pan(self.mouse, current)
        self.mouse = current
        self.previous_buttons = buttons
        if inside and not io.want_capture_mouse and self.scroll_pending:
            self.trackball.distance = float(np.clip(self.trackball.distance*math.exp(-.12*self.scroll_pending), .2, 100000))
        self.scroll_pending = 0.

    def load_model(self, path=None, role='object'):
        path = path or self.model_path
        parts = import_model(path)
        name = Path(path).name
        root = Node(name)
        root.add(*(Node(f'Part {i+1}', mesh) for i, mesh in enumerate(parts)))
        obj = SceneObject(f'{role}: {name}', root, kind=role)
        #if role == 'object':
            # OpenGL colors are normalized floats: 128/255 = middle gray.
        obj.color = [255/255, 255/255, 255/255]
        if role == 'object':
            obj.mode = PHONG
        if role != 'object':
            obj.mode = PHONG
        self.add_object(obj)
        self.status = f'Loaded {role} model {name}.'

    def load_texture(self):
        obj = self.active
        if obj is None:
            raise ValueError('Select an object first.')
        texture = Texture(Path(self.texture_path).expanduser())
        if obj.texture:
            obj.texture.close()
        obj.texture = texture; obj.texture_path = self.texture_path; obj.mode = TEXTURE
        self.status = f'Texture loaded on {obj.name}.'

    def browse(self, kind):
        try:
            path = choose_file(kind)
            if path:
                if kind == 'model':
                    self.model_path = path
                else:
                    self.texture_path = path
        except Exception as exc:
            raise RuntimeError('File chooser unavailable. Paste a full path into the text field. '+str(exc)) from exc

    def browse_model(self, role):
        path = choose_file('model')
        if path:
            if role == 'scene':
                self.scene_model_path = path
            elif role == 'object':
                self.object_model_path = path
            else:
                self.model_path = path

    def capture_rgb(self, path, x, y, width, height):
        """Save only the rendered canvas as a bottom-up-correct RGB PNG."""
        pixels = GL.glReadPixels(x, y, width, height, GL.GL_RGB, GL.GL_UNSIGNED_BYTE)
        image = np.frombuffer(pixels, dtype=np.uint8).reshape(height, width, 3)
        Image.fromarray(image[::-1], mode='RGB').save(path)

    def export_depth_map(self, viewport, directory, stem):
        """Save linear camera distance as a 16-bit grayscale depth image."""
        directory.mkdir(parents=True, exist_ok=True)
        x, y, width, height = viewport
        raw = GL.glReadPixels(x, y, width, height, GL.GL_DEPTH_COMPONENT, GL.GL_FLOAT)
        depth = np.frombuffer(raw, dtype=np.float32).reshape(height, width)[::-1]
        ndc = depth*2.0 - 1.0
        if self.last_orthographic:
            distance = self.last_near + depth*(self.last_far-self.last_near)
        else:
            distance = (2.0*self.last_near*self.last_far) / (
                self.last_far+self.last_near-ndc*(self.last_far-self.last_near))
        # The projection far plane is intentionally generous for rendering, but
        # using it directly makes normal scene distances look almost black.
        # Normalize against the visible surfaces for a useful grayscale map.
        visible = depth < .999999
        if np.any(visible):
            visible_distances = distance[visible]
            depth_min = float(visible_distances.min())
            depth_max = float(visible_distances.max())
            span = max(depth_max-depth_min, 1e-6)
            normalized = np.clip((distance-depth_min)/span, 0., 1.)
        else:
            normalized = np.ones_like(distance)
        normalized[~visible] = 1.
        Image.fromarray(np.round(normalized*65535).astype(np.uint16), mode='I;16').save(
            directory/f'{stem}.png')

    def yolo_annotations(self, viewport):
        """Project each visible SceneObject to one normalized YOLO box."""
        _, _, width, height = viewport
        labels = []
        class_ids = {'scene': 0, 'object': 1, 'other': 2}
        for obj in self.objects:
            if not obj.visible:
                continue
            projected = []
            for node, world in obj.root.walk(obj.matrix(), obj.time):
                positions = node.mesh.positions
                homogenous = np.column_stack((positions, np.ones(len(positions))))
                clip = (self.last_projection @ self.last_view @ world @ homogenous.T).T
                valid = clip[:, 3] > 1e-6
                if np.any(valid):
                    ndc = clip[valid, :3] / clip[valid, 3:4]
                    projected.append(ndc[:, :2])
            if not projected:
                continue
            points = np.concatenate(projected)
            x = (points[:, 0] + 1.)*.5*width
            y = (1. - points[:, 1])*.5*height
            left, right = np.clip([x.min(), x.max()], 0, width)
            top, bottom = np.clip([y.min(), y.max()], 0, height)
            box_width, box_height = right-left, bottom-top
            if box_width <= 0 or box_height <= 0:
                continue
            class_id = class_ids.get(obj.kind, class_ids['other'])
            labels.append(f'{class_id} {((left+right)/2)/width:.6f} '
                          f'{((top+bottom)/2)/height:.6f} '
                          f'{box_width/width:.6f} {box_height/height:.6f}')
        return labels

    def write_yolo_classes(self, directory):
        (directory/'classes.txt').write_text('scene\nobject\nother\n', encoding='utf-8')

    def export_instance_masks(self, viewport, directory, stem):
        """Render an instance-ID image and binary mask for each visible object."""
        masks_dir = directory/'masks'
        ids_dir = directory/'instance_ids'
        colors_dir = directory/'class_colors'
        masks_dir.mkdir(parents=True, exist_ok=True)
        ids_dir.mkdir(parents=True, exist_ok=True)
        colors_dir.mkdir(parents=True, exist_ok=True)
        visible = [(index, obj) for index, obj in enumerate(self.objects) if obj.visible]
        if len(visible) > 254:
            raise ValueError('At most 254 visible objects can be exported as 8-bit instance IDs.')
        saved = [(obj, obj.mode, list(obj.color), obj.vertex_colors, obj.preserve_part_colors)
                 for _, obj in visible]
        saved_nodes = []
        for _, obj in visible:
            for node, _ in obj.root.walk(obj.matrix(), obj.time):
                saved_nodes.append((node, node.unlit))
        old_background = list(self.background)
        try:
            self.background = [0., 0., 0.]
            for instance_id, (_, obj) in enumerate(visible, start=1):
                value = instance_id/255.
                obj.mode = FLAT
                obj.color = [value, value, value]
                obj.vertex_colors = False
                obj.preserve_part_colors = False
                for node, _ in obj.root.walk(obj.matrix(), obj.time):
                    node.unlit = False
            self.render_canvas(*viewport)
            x, y, width, height = viewport
            pixels = GL.glReadPixels(x, y, width, height, GL.GL_RGB, GL.GL_UNSIGNED_BYTE)
            image = np.frombuffer(pixels, dtype=np.uint8).reshape(height, width, 3)[::-1]
            instance_ids = image[:, :, 0]
            Image.fromarray(instance_ids, mode='L').save(ids_dir/f'{stem}.png')
            metadata = []
            class_ids = {'scene': 0, 'object': 1, 'other': 2}
            class_colors = {
                'scene': (0, 0, 255),    # blue
                'object': (255, 0, 0),  # red
                'other': (255, 255, 0), # yellow
            }
            color_image = np.zeros((height, width, 3), dtype=np.uint8)
            for instance_id, (_, obj) in enumerate(visible, start=1):
                mask = np.where(instance_ids == instance_id, 255, 0).astype(np.uint8)
                if not np.any(mask):
                    continue
                mask_name = f'{stem}_instance_{instance_id:03d}.png'
                Image.fromarray(mask, mode='L').save(masks_dir/mask_name)
                class_id = class_ids.get(obj.kind, class_ids['other'])
                class_name = obj.kind if obj.kind in class_colors else 'other'
                color_image[instance_ids == instance_id] = class_colors[class_name]
                metadata.append(f'{instance_id} {class_id} {obj.name} {mask_name}')
            Image.fromarray(color_image, mode='RGB').save(colors_dir/f'{stem}.png')
            (directory/f'{stem}.txt').write_text('\n'.join(metadata) + ('\n' if metadata else ''), encoding='utf-8')
        finally:
            for obj, mode, color, vertex_colors, preserve_part_colors in saved:
                obj.mode = mode
                obj.color = color
                obj.vertex_colors = vertex_colors
                obj.preserve_part_colors = preserve_part_colors
            for node, unlit in saved_nodes:
                node.unlit = unlit
            self.background = old_background
            self.render_canvas(*viewport)

    def object_bounds(self, obj, position=None):
        """Return the object's world-space AABB, optionally at a test position."""
        original = obj.position
        if position is not None:
            obj.position = list(position)
        points = []
        for node, world in obj.root.walk(obj.matrix(), obj.time):
            vertices = node.mesh.positions @ world[:3, :3].T + world[:3, 3]
            points.extend((vertices.min(axis=0), vertices.max(axis=0)))
        obj.position = original
        if not points:
            return None
        points = np.asarray(points)
        return points.min(axis=0), points.max(axis=0)

    def scene_bounds(self):
        bounds = [self.object_bounds(obj) for obj in self.objects if obj.kind == 'scene']
        bounds = [item for item in bounds if item is not None]
        if not bounds:
            return None
        return (np.min([item[0] for item in bounds], axis=0),
                np.max([item[1] for item in bounds], axis=0))

    def randomize_scene(self, rng):
        for index, obj in enumerate(self.objects):
            if obj.kind == 'scene':
                continue
            if not self.keep_object_position:
                bounds = self.scene_bounds() if self.constrain_object_to_scene else None
                if bounds is not None:
                    scene_lo, scene_hi = bounds
                    object_bounds = self.object_bounds(obj, [0., 0., 0.])
                    if object_bounds is not None:
                        object_lo, object_hi = object_bounds
                        margin = .02 * np.maximum(scene_hi - scene_lo, .01)
                        low = scene_lo + margin - object_lo
                        high = scene_hi - margin - object_hi
                        if np.all(low <= high):
                            obj.position = [rng.uniform(float(a), float(b)) for a, b in zip(low, high)]
                        else:
                            obj.position = list((scene_lo + scene_hi - object_lo - object_hi) / 2)
                    else:
                        obj.position = list((scene_lo + scene_hi) / 2)
                else:
                    obj.position = [rng.uniform(-1.8, 1.8), rng.uniform(-1.1, 1.1), rng.uniform(-.5, .5)]
            if not self.keep_object_rotation:
                obj.rotation = [rng.uniform(-180, 180) for _ in range(3)]
            if not self.keep_object_scale:
                size = rng.uniform(.55, 1.45)
                obj.scaling = [size*rng.uniform(.85, 1.15) for _ in range(3)]
            if obj.kind == 'scene':
                obj.color = [rng.uniform(.15, .95) for _ in range(3)]
            if obj.kind == 'object':
                # Do not let the object's position change its visible material color.
                obj.mode = PHONG
            elif obj.texture is not None and rng.random() < .35:
                obj.mode = TEXTURE
            else:
                obj.mode = PHONG
        if not self.stable_scene:
            self.renderer.light = [rng.uniform(-6, 6), rng.uniform(2, 8), rng.uniform(2, 8)]
            self.background = [rng.uniform(.015, .12), rng.uniform(.02, .14), rng.uniform(.03, .18)]
            self.trackball = Trackball(yaw=rng.uniform(-180, 180), roll=rng.uniform(-20, 20),
                                       pitch=rng.uniform(-25, 25), distance=rng.uniform(5, 10))

    def export_dataset(self, viewport):
        if not self.objects:
            raise ValueError('Import or add at least one object before exporting.')
        output = Path(self.dataset_dir).expanduser()
        yolo_output = Path(self.yolo_dir).expanduser()
        segmentation_output = Path(self.segmentation_dir).expanduser()
        output.mkdir(parents=True, exist_ok=True)
        (yolo_output/'images').mkdir(parents=True, exist_ok=True)
        (yolo_output/'labels').mkdir(parents=True, exist_ok=True)
        self.write_yolo_classes(yolo_output)
        x, y, width, height = viewport
        rng = random.Random(self.dataset_seed)
        # Save the original state of all objects before randomization so we
        # can restore them after the export loop (the viewport would otherwise
        # show the last randomised colors after the batch finishes).
        original_state = [
            (obj,
             list(obj.color),
             list(obj.position),
             list(obj.rotation),
             list(obj.scaling),
             obj.mode)
            for obj in self.objects
        ]
        original_light = list(self.renderer.light)
        original_background = list(self.background)
        original_trackball = self.trackball
        try:
            for index in range(self.dataset_count):
                self.randomize_scene(rng)
                self.render_canvas(*viewport)
                self.capture_rgb(output/f'scene_{index:04d}.png', x, y, width, height)
                self.export_depth_map(viewport, Path(self.depth_dir).expanduser(), f'scene_{index:04d}')
                (yolo_output/'images'/f'scene_{index:04d}.png').write_bytes(
                    (output/f'scene_{index:04d}.png').read_bytes())
                labels = self.yolo_annotations(viewport)
                (yolo_output/'labels'/f'scene_{index:04d}.txt').write_text(
                    '\n'.join(labels) + ('\n' if labels else ''), encoding='utf-8')
                self.export_instance_masks(viewport, segmentation_output, f'scene_{index:04d}')
        finally:
            # Restore every object to the state it had before the export.
            for obj, color, position, rotation, scaling, mode in original_state:
                obj.color = color
                obj.position = position
                obj.rotation = rotation
                obj.scaling = scaling
                obj.mode = mode
            self.renderer.light = original_light
            self.background = original_background
            self.trackball = original_trackball
            self.render_canvas(*viewport)
        self.status = f'Exported {self.dataset_count} RGB images to {output}.'

    def render_canvas(self, x, y, width, height):
        """Render the 3D canvas and return its framebuffer viewport."""
        GL.glClearColor(*self.background, 1)
        GL.glClear(GL.GL_COLOR_BUFFER_BIT | GL.GL_DEPTH_BUFFER_BIT)
        GL.glViewport(x, y, width, height)
        aspect = width/max(height, 1)
        distance = self.trackball.distance
        near, far = max(.001, distance*.001), max(100., distance*100)
        self.last_near, self.last_far = near, far
        self.last_orthographic = self.orthographic
        if self.orthographic:
            half = distance*math.tan(math.radians(35)/2)
            projection = ortho(-half*aspect, half*aspect, -half, half, near, far)
        else:
            projection = perspective(35, aspect, near, far)
        from cglibs.cglibs.transform import translate
        view = self.trackball.view_matrix() @ translate(-self.focus)
        self.last_projection = projection
        self.last_view = view
        self.renderer.draw(self.objects, projection, view)
        GL.glViewport(0, 0, *glfw.get_framebuffer_size(self.win))
        return x, y, width, height

    def menu_bar(self):
        if imgui.begin_main_menu_bar():
            if imgui.begin_menu('Scene', True):
                if imgui.menu_item('Clear scene')[0]:
                    self.clear_scene()
                if imgui.menu_item('Focus selected', 'Home')[0]:
                    self.focus_selected()
                if imgui.menu_item('Exit', 'Esc')[0]:
                    glfw.set_window_should_close(self.win, True)
                imgui.end_menu()
            if imgui.begin_menu('View', True):
                clicked, _ = imgui.menu_item('Orthographic projection', None, self.orthographic)
                if clicked:
                    self.orthographic = not self.orthographic
                if imgui.menu_item('Front view')[0]:
                    self.focus_selected()
                imgui.end_menu()
            imgui.text('  CG ASSIGNMENT 2  |  Use the left panel to add objects and export datasets.  |  ')
            imgui.end_main_menu_bar()

    def creation_panel(self):
        width, height = glfw.get_window_size(self.win)
        imgui.set_next_window_position(0, 25)
        imgui.set_next_window_size(self.LEFT, height-25)
        flags = imgui.WINDOW_NO_MOVE | imgui.WINDOW_NO_RESIZE | imgui.WINDOW_NO_COLLAPSE
        imgui.begin('Create and scene', flags=flags)
        if imgui.collapsing_header('Import scene OBJ / PLY')[0]:
            _, self.scene_model_path = imgui.input_text('Scene path', self.scene_model_path, 2048)
            if imgui.button('Browse scene'):
                self.attempt(lambda: self.browse_model('scene'))
            imgui.same_line()
            if imgui.button('Import scene'):
                self.attempt(lambda: self.load_model(self.scene_model_path, 'scene'))
        if imgui.collapsing_header('Import object OBJ / PLY')[0]:
            _, self.object_model_path = imgui.input_text('Object path', self.object_model_path, 2048)
            if imgui.button('Browse object'):
                self.attempt(lambda: self.browse_model('object'))
            imgui.same_line()
            if imgui.button('Import object'):
                self.attempt(lambda: self.load_model(self.object_model_path, 'object'))
        if imgui.collapsing_header('Import other OBJ / PLY')[0]:
            _, self.model_path = imgui.input_text('Model path', self.model_path, 2048)
            if imgui.button('Browse model'):
                self.attempt(lambda: self.browse_model('model'))
            imgui.same_line()
            if imgui.button('Import model'):
                self.attempt(lambda: self.load_model(self.model_path, 'model'))
        imgui.separator()
        imgui.text(f'Scene objects ({len(self.objects)})')
        imgui.begin_child('Object list', 0, 135, border=True)
        for i, obj in enumerate(self.objects):
            clicked, _ = imgui.selectable(f'{i+1}. {obj.name}##object{i}', i == self.selected)
            if clicked:
                self.selected = i
        imgui.end_child()
        if imgui.button('Remove selected'):
            self.remove_selected()
        imgui.same_line()
        if imgui.button('Clear all'):
            self.clear_scene()
        obj = self.active
        if obj is not None and imgui.collapsing_header('Selected transform', flags=imgui.TREE_NODE_DEFAULT_OPEN)[0]:
            imgui.text_wrapped(f'Selected: {obj.name}')
            _, values = imgui.drag_float3('Position', *obj.position, change_speed=.02)
            obj.position = list(values)
            _, values = imgui.drag_float3('Rotation', *obj.rotation, change_speed=.5)
            obj.rotation = list(values)
            _, values = imgui.drag_float3('Scale', *obj.scaling, change_speed=.01)
            obj.scaling = [max(.01, value) for value in values]
            if imgui.button('Reset transform'):
                obj.position = [0., 0., 0.]
                obj.rotation = [0., 0., 0.]
                obj.scaling = [1., 1., 1.]
            imgui.same_line()
            if imgui.button('Focus selected'):
                self.focus_selected()
            imgui.text_wrapped('Shift + left-drag on the canvas moves the selected model.')
        if imgui.collapsing_header('Dataset export')[0]:
            _, self.dataset_dir = imgui.input_text('Output folder', self.dataset_dir, 2048)
            _, self.yolo_dir = imgui.input_text('YOLO folder', self.yolo_dir, 2048)
            _, self.segmentation_dir = imgui.input_text('Segmentation folder', self.segmentation_dir, 2048)
            _, self.depth_dir = imgui.input_text('Depth folder', self.depth_dir, 2048)
            _, self.dataset_count = imgui.input_int('Number of images', self.dataset_count)
            self.dataset_count = max(1, min(self.dataset_count, 10000))
            _, self.dataset_seed = imgui.input_int('Random seed', self.dataset_seed)
            _, self.stable_scene = imgui.checkbox('Keep scene/camera fixed', self.stable_scene)
            _, self.keep_object_scale = imgui.checkbox('Keep object scale', self.keep_object_scale)
            _, self.keep_object_rotation = imgui.checkbox('Keep object rotation', self.keep_object_rotation)
            _, self.keep_object_position = imgui.checkbox('Keep object position', self.keep_object_position)
            _, self.constrain_object_to_scene = imgui.checkbox('Constrain position to scene', self.constrain_object_to_scene)
            bounds = self.scene_bounds()
            if bounds is not None:
                scene_size = bounds[1] - bounds[0]
                imgui.text(f'Scene size XYZ: {scene_size[0]:.2f}, {scene_size[1]:.2f}, {scene_size[2]:.2f}')
            if imgui.button('Export current RGB'):
                self.export_current_requested = True
            if imgui.button('Generate RGB dataset'):
                self.export_batch_requested = True
            imgui.text_wrapped('Variations include object transforms/colors, light, background and camera angle.')
        if imgui.collapsing_header('Texture image')[0]:
                
                _, self.texture_path = imgui.input_text('Image path', self.texture_path, 2048)
                if imgui.button('Browse image'):
                    self.attempt(lambda: self.browse('image'))
                imgui.same_line()
                if imgui.button('Apply texture'):
                    self.attempt(self.load_texture)
                if not self.objects:
                    imgui.text_wrapped('Import or add at least one object before exporting.')
                else:
                    imgui.text_wrapped('Current: '+(obj.texture_path or 'Built-in checker'))
        if imgui.collapsing_header('Camera and lighting', flags=imgui.TREE_NODE_DEFAULT_OPEN)[0]:
            _, self.orthographic = imgui.checkbox('Orthographic', self.orthographic)
            _, self.renderer.ambient = imgui.slider_float('Ambient', self.renderer.ambient, 0., 1.)
            _, light = imgui.slider_float3('Light XYZ', *self.renderer.light, min_value=-10, max_value=10)
            self.renderer.light = list(light)
            _, background = imgui.color_edit3('Background', *self.background)
            self.background = list(background)
        imgui.separator()
        imgui.text_colored('Status', *( (1., .45, .4) if self.is_error else (.4, .8, .65)))
        imgui.text_wrapped(self.status)
        imgui.end()



    def draw_frame(self, dt):
        self.gui.process_inputs()
        imgui.new_frame()
        self.menu_bar(); self.creation_panel();
        self.canvas_input()
        for obj in self.objects:
            obj.tick(min(dt, .1))
        fw, fh = glfw.get_framebuffer_size(self.win)
        ww, wh = glfw.get_window_size(self.win)
        if fw == 0 or fh == 0:
            imgui.render()
            return
        GL.glViewport(0, 0, fw, fh)
        GL.glClearColor(*self.background, 1)
        GL.glClear(GL.GL_COLOR_BUFFER_BIT | GL.GL_DEPTH_BUFFER_BIT)
        sx, sy = fw/max(ww, 1), fh/max(wh, 1)
        canvas_width = max(1, round((ww-self.LEFT-self.RIGHT)*sx))
        canvas_height = max(1, round((wh-25)*sy))
        viewport = (round(self.LEFT*sx), 0, canvas_width, canvas_height)
        self.render_canvas(*viewport)
        if self.export_current_requested:
            output = Path(self.dataset_dir).expanduser()
            output.mkdir(parents=True, exist_ok=True)
            self.capture_rgb(output/'scene_current.png', *viewport)
            self.status = f'Exported RGB image to {output/"scene_current.png"}.'
            self.export_current_requested = False
        if self.export_batch_requested:
            try:
                self.export_dataset(viewport)
            except Exception as exc:
                self.status = f'{type(exc).__name__}: {exc}'
                self.is_error = True
            self.export_batch_requested = False
        GL.glViewport(0, 0, fw, fh)
        imgui.render()
        self.gui.render(imgui.get_draw_data())

    def run(self, max_frames=0):
        last = glfw.get_time(); frame = 0
        while not glfw.window_should_close(self.win):
            glfw.poll_events()
            now = glfw.get_time()
            self.draw_frame(now-last); last = now
            glfw.swap_buffers(self.win)
            frame += 1
            if max_frames and frame >= max_frames:
                break

    def close(self):
        self.clear_scene()
        self.renderer.close()
        self.gui.shutdown()
        imgui.destroy_context(self.gui_context)
        glfw.destroy_window(self.win)
