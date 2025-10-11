# Capstone-F25-4

## Initial Requirements

### MAKE SURE YOU ARE RUNNING PYTHON 3.8
### MAKE SURE YOU PULLED OUR LFS FILES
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

1) Install and unzip the AI model
- from `https://github.com/fishial/fish-identification?tab=readme-ov-file` install the ConvNeXt Tiny fish classification model into the models/ folder

- then:
`unzip models/fish_classification.zip -d models/fish_classification`

2) Create virtual environment and install required packages
- Ensure you are on python 3.8 here

```
sudo apt update
sudo apt install software-properties-common -y
sudo add-apt-repository ppa:deadsnakes/ppa -y
sudo apt update
sudo apt install python3.8 python3.8-venv python3.8-dev -y
```
  
Run the following commands:
`python3.8 -m venv venv`
`source venv/bin/activate`
`pip install -r requirements.txt`

3) Use classify_fish.py
- Place a picture of a fish you want to classify in test_images/{image}
- run the classify_fish.py script to get the name of the species
`python main.py {path to your fish image}`

# For future use, not yet
3) Run `docker compose up -d`


