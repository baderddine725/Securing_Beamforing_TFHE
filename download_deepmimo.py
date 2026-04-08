#!/usr/bin/env python3
import sys
try:
    import deepmimo as dm
    print("Using deepmimo module...")
except ImportError:
    try:
        import DeepMIMOv3 as dm
        print("Using DeepMIMOv3 module...")
    except ImportError:
        print("Error: Could not import deepmimo or DeepMIMOv3")
        sys.exit(1)

print("Downloading O1_28 scenario (this may take a few minutes)...")
dm.download('O1_28')
print("Download complete!")
