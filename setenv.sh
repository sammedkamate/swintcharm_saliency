#to run this sh setenv.sh
# pip install opencv-python
pip install absl-py tensorflow tensorflow-addons tensorflow-compression mediapy tensorflow-datasets
python -m pip install tensorflow[and-cuda]
pip install 'keras<3.0.0' mediapipe-model-maker opencv-python-headless
apt-get update
apt-get install -y libgl1-mesa-glx
apt-get install -y libglib2.0-0
pip install tensorflow[and-cuda]==2.15.1
pip install torch==2.1.2 torchvision==0.16.2
pip install basicsr lpips 
pip install torchmetrics torch-fidelity
# pip install tensorflow-gan
# apt-get install ffmpeg
