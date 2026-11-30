# 3D Scene Dataset Generator

This Python/OpenGL application imports 3D models, arranges them in a scene,
supports interactive camera and object controls, and generates computer-vision
datasets.

It exports RGB images, YOLO detection labels, instance-segmentation masks,
class-colored segmentation previews, instance-ID maps, and grayscale depth
maps.

## Requirements and installation

- Python 3.11 recommended
- OpenGL 3.3 or newer
- A desktop session with a working GLFW/OpenGL driver

From the project directory:

```powershell
python -m pip install -r requirements.txt
python main.py
```

For Conda on Windows:

```powershell
conda create -n scene_dataset python=3.11 -y
conda activate scene_dataset
python -m pip install -r requirements.txt
python main.py
```

## Importing models

### Import scene OBJ / PLY

Use this section for the environment, such as a room. Browse for a file or
paste its path, then click **Import scene**. The imported model receives the
`scene` role.

### Import object OBJ / PLY

Use this section for the main foreground object. Click **Import object** after
selecting a file. The model receives the `object` role and is class `1` in
dataset labels.

### Import other OBJ / PLY

Use this section for additional props or models. These receive the `model` role
and are classified as `other` in dataset labels.

All imported models appear in the **Scene objects** list. Select an item there
to transform or remove it.

## Camera and object controls

The **Selected transform** panel provides:

- **Position**: X/Y/Z translation
- **Rotation**: X/Y/Z rotation
- **Scale**: object size
- **Reset transform**: restore the default transform
- **Focus selected**: center and fit the camera on the selected model

Canvas controls:

- Left-drag: orbit the camera
- Right-drag: pan the camera
- Mouse wheel: zoom the camera
- Shift + left-drag: move the selected model in the camera plane
- Home: focus the selected model
- Delete: remove the selected model
- Escape: close the application

The **Camera and lighting** panel controls perspective/orthographic projection,
ambient light, light position, and background color.

## Dataset export

Open **Dataset export** and configure the output folders, number of images, and
random seed. Click **Export current RGB** for one RGB image, or **Generate RGB
dataset** for all configured outputs.

The same random seed reproduces the same variations. Depending on the options,
the generator can vary object position, rotation, scale, color, lighting,
background, and camera angle.

Useful stability options are:

- **Keep scene/camera fixed**: keeps the environment, camera, lighting, and
  background stable.
- **Keep object scale**: preserves the selected object scale.
- **Keep object rotation**: preserves the selected object rotation.
- **Keep object position**: preserves the selected object position.
- **Constrain position to scene**: samples randomized positions inside the
  scene bounding box and displays its X/Y/Z size.

## RGB output

The configured output folder contains clean viewport images without GUI panels:

```text
dataset/
└── scene_0000.png
```

## YOLO object detection

The YOLO folder contains:

```text
dataset_yolo/
├── images/scene_0000.png
├── labels/scene_0000.txt
└── classes.txt
```

Each label uses normalized YOLO detection format:

```text
class_id center_x center_y width height
```

Class IDs are:

```text
0 = scene
1 = object
2 = other
```

Bounding boxes are stored in the text files and are not drawn on the RGB image.

## Instance segmentation

The segmentation folder contains:

```text
dataset_segmentation/
├── instance_ids/scene_0000.png
├── masks/scene_0000_instance_001.png
├── class_colors/scene_0000.png
└── scene_0000.txt
```

`masks/` contains binary masks: black is background and white is the selected
instance. `instance_ids/` stores numeric pixel IDs: `0` is background, `1` is
instance 1, `2` is instance 2, and so on. These images look nearly black in a
normal viewer because the ID values are small and are intended for processing.

`class_colors/` is a visual preview:

- Blue: scene
- Red: object
- Yellow: other imported model
- Black: background

The metadata file maps each instance to its class and mask filename. An entire
imported `.obj` file is one instance. To get separate masks for furniture or
other parts, split the model or import each part separately.

## Depth maps

Depth maps are written to:

```text
dataset_depth/
└── scene_0000.png
```

They are 16-bit grayscale images representing linearized camera distance:

- Darker pixels: closer visible surfaces
- Brighter pixels: farther visible surfaces
- White pixels: background/no geometry

The visible depth range is normalized per image to make depth differences easy
to inspect.

## Project structure

```text
main.py                 Application entry point
assignment/app.py       GUI, imports, controls, and dataset export
assignment/scene.py     Scene objects, transforms, and hierarchy
assignment/geometry.py  Mesh loading and geometry utilities
assignment/rendering.py OpenGL renderer, textures, and GPU mesh cache
cglibs/cglibs/          GLFW, trackball, shader, buffer, and transform helpers
shaders/                Vertex and fragment shaders
assets/                 Sample models and textures
```

## Troubleshooting

For `ModuleNotFoundError`, activate the intended environment and run:

```powershell
python -m pip install -r requirements.txt
```

For OpenGL/GLFW errors, run from a desktop session and verify that the GPU
driver supports OpenGL 3.3 or newer.

If a model is not visible, select it and click **Focus selected** or press
**Home**, then check its Position, Rotation, and Scale values.
