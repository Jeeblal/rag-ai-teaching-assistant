#This is used for downlaod a folder from google colab
from google.colab import files
import shutil

# Compress the 'json' folder into a zip file
shutil.make_archive("json_folder", 'zip', "json")

# Download the zip file
files.download("json_folder.zip")