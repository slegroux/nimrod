.PHONY: nimrod-dev nimrod push

IMAGE_TAG ?= nimrod

# the build context is the repository root: the image installs nimrod from it
nimrod-dev:
	docker build --network host -t nimrod-dev -f Dockerfile ..

nimrod:
	docker build --network host -t nimrod -f Dockerfile ..

push:
	docker image tag ${IMAGE_TAG} slegroux/${IMAGE_TAG}
	docker image push slegroux/${IMAGE_TAG}
