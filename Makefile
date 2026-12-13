IMAGE_NAME := jed_chihi_4dasi1_mlops
DOCKERHUB_USER := jedchihi
TAG := latest

.PHONY: build run push

build:
	sudo docker build -t $(IMAGE_NAME):$(TAG) .

run:
	sudo docker run --rm --name house-prices-api -p 8000:8000 $(IMAGE_NAME):$(TAG)

push:
	sudo docker tag $(IMAGE_NAME):$(TAG) $(DOCKERHUB_USER)/$(IMAGE_NAME):$(TAG)
	sudo docker push $(DOCKERHUB_USER)/$(IMAGE_NAME):$(TAG)
