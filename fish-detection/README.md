# Dangerous Fish Detection

## Initial Requirements

1) MAKE SURE YOU ARE RUNNING PYTHON 3.8
2) MAKE SURE YOU PULLED OUR LFS FILES
```
# Install Git LFS if not already installed
sudo apt-get install git-lfs -y

# Enable LFS for your user
git lfs install

# Pull actual binary files for this repo
git lfs pull
```

- It is highly recommended to run everything on a Linux VM
- Make sure you have Docker, Docker Compose, and Python installed on your machine

# if running jetson
- build the jetson image
`docker buildx build --platform linux/arm64 -t registry.gitlab.com/pickgamers721/capstone-f25-4:jetson --load .`
- open docker-compose.yml and do as the comments say

- Run `docker compose up -d` to stand everything up

With the simple command above, everything should be able to run on its own smoothly

# Running images through pipeline
A folder called 'inbox' should have been created
You can place any image you want identified in there

# Results
folder called output should have been created
CSV's of what has been identified should be available there

# Other folders
failed - images that were failed to be indentified
processed - images that were successfully indeitified
temp - temporary images for current run

# If running through WSL, you need to share camera
usbipd attach --wsl --busid 2-3

