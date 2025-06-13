"""
Iterate over all the parquet files and take a maximum of 5 
structures to be considered representative of the family.
discard all the others.
"""

import pandas as pd
import glob
import shutil
import os
import json
