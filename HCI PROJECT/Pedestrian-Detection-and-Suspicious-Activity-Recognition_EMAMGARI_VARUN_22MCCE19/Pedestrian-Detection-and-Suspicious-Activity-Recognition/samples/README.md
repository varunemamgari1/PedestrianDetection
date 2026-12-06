`vtest.avi` is the 768x576, 10 fps, 79.5 s pedestrian sample sequence distributed with OpenCV
(`samples/data/vtest.avi` in https://github.com/opencv/opencv). It is used for the video experiments and the demo.
Try it in the web app (Video analysis tab) or with:

    curl -F file=@samples/vtest.avi "http://localhost:8000/analyze-video?frame_stride=1&return_video=true&snapshots=true"
