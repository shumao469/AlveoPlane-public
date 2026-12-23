import os
import slicer
try:
    path = os.environ.get('ALVEOPLANE_REVIEW_IMAGE', '')
    volume = None
    if path and os.path.isfile(path):
        volume = slicer.util.loadVolume(path)
        if volume:
            volume.SetName('Research CBCT')
    slicer.util.selectModule('AlveoPlaneReview')
    widget = slicer.modules.alveoplanereview.widgetRepresentation().self()
    if volume:
        widget.volume.setCurrentNode(volume)
    json_path = os.environ.get('ALVEOPLANE_REVIEW_JSON', '')
    if json_path and os.path.isfile(json_path):
        widget.jsonPath.currentPath = json_path
except Exception as exc:
    print('AlveoPlane review startup:', str(exc))
