import json
import os
import slicer
result={'AlveoPlaneReview':hasattr(slicer.modules,'alveoplanereview')}
with open(os.environ['ALVEOPLANE_REGISTRATION_REPORT'],'w') as f:
    json.dump(result,f,indent=2)
print('Module discovery:',result)
slicer.util.exit(0 if all(result.values()) else 1)
