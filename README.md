<div align="center">

# 🎾 AI Tennis Match Analyzer

### Turning Tennis Match Footage into Intelligent Match Insights

An AI-powered tennis match analysis system built using
Computer Vision, Deep Learning, Object Detection, and Object Tracking.

<br>

![Python](https://img.shields.io/badge/Python-3.10%2B-blue)
![Streamlit](https://img.shields.io/badge/Framework-Streamlit-FF4B4B)
![YOLO](https://img.shields.io/badge/Object%20Detection-YOLO-orange)
![OpenCV](https://img.shields.io/badge/Computer%20Vision-OpenCV-green)
![PyTorch](https://img.shields.io/badge/Deep%20Learning-PyTorch-red)
![Status](https://img.shields.io/badge/Project-Prototype-blueviolet)

<br>

**Upload a tennis match video. Let AI analyse the game. 
Visualize the results.**

</div>

---

# 📌 Table of Contents

- [Overview](#-overview)
- [Project Preview](#-project-preview)
- [Key Features](#-key-features)
- [How It Works](#-how-it-works)
- [System Architecture](#-system-architecture)
- [Technology Stack](#-technology-stack)
- [Project Structure](#-project-structure)
- [Installation](#-installation)
- [Running the Application](#-running-the-application)
- [Using the Application](#-using-the-application)
- [Sample Input and Output](#-sample-input-and-output)
- [AI Models and Methodology](#-ai-models-and-methodology)
- [Analysis and Visualizations](#-analysis-and-visualizations)
- [Hardware Requirements](#-hardware-requirements)
- [Current Limitations](#-current-limitations)
- [Future Improvements](#-future-improvements)
- [Documentation](#-documentation)
- [Contributing](#-contributing)
- [License](#-license)

---

# 🚀 Overview

**AI Tennis Match Analyzer** is a Computer Vision-based application
designed to analyse tennis match videos and extract meaningful
information about players, ball movement, and match activity.

Traditional tennis analysis often requires manual observation,
video reviewing, and time-consuming performance evaluation.

This project explores how Artificial Intelligence and Computer
Vision can automate parts of this process.

Users can upload a tennis match video through an interactive
Streamlit interface. The application processes the video using
OpenCV, detects objects using YOLO, tracks players using ByteTrack,
and generates visual analytics from the extracted information.

The system aims to transform raw tennis footage into structured
match data and visual insights.

### 🎯 Main Objective

To develop an AI-powered sports analytics system capable of:

- Detecting tennis players and the tennis ball.
- Tracking player movement across video frames.
- Analysing ball movement and trajectories.
- Identifying potential tennis shot events.
- Classifying tennis shots using a CNN-based approach.
- Generating an annotated match video.
- Presenting match statistics through an interactive dashboard.

---

# 🖼️ Project Preview

## 1. Application Dashboard

<!-- Replace dashboard.png with your actual dashboard screenshot -->

![Application Dashboard](assets/dashboard.png)

## 2. Home Page and Video Upload

![Home Page](assets/home.png)

## 3. Object Detection

![Object Detection](assets/detection.png)

## 4. Player Tracking

![Player Tracking](assets/tracking.png)

## 5. System Architecture

![System Architecture](assets/architecture.png)

---

# ✨ Key Features

### 🎥 1. Video Upload and Validation

- Upload tennis match videos.
- Supports MP4, AVI, and MOV formats where supported.
- Extracts video metadata.
- Displays video duration, FPS, and resolution.
- Validates uploaded video files before processing.

### 🎯 2. AI-Based Object Detection

Uses YOLO for identifying important objects in tennis footage.

Target objects:

- Player 1
- Player 2
- Tennis Ball
- Referee (when supported by the model)

Bounding boxes and confidence scores are displayed for detected objects.

### 🏃 3. Player Tracking

ByteTrack is used to maintain player identities across consecutive
video frames.

Features include:

- Tracking IDs.
- Player position tracking.
- Detection history.
- Player movement analysis.
- Annotated tracking visualization.

### 🎾 4. Tennis Ball Tracking

The system includes a separate ball detection pipeline.

It aims to:

- Detect the tennis ball.
- Track detected ball positions.
- Analyse ball movement.
- Estimate ball trajectories.
- Identify potential hits and bounces.

Ball detection performance depends on the availability and quality
of tennis-specific model weights.

### 🧠 5. Shot Classification

A CNN-based classification module is designed to identify different
types of tennis shots.

Target classifications:

- Forehand
- Backhand
- Serve
- Volley
- Smash

The classification module requires appropriately trained model
weights and labelled training data.

Unclassified events are not presented as confirmed shot predictions.

### 📊 6. Match Analytics Dashboard

The application converts extracted tracking information into
visual statistics.

Potential analytics include:

- Player detection statistics.
- Player movement heatmaps.
- Ball movement trajectories.
- Shot distribution.
- Player comparison.
- Match activity statistics.

### 📥 7. Downloadable Results

Users can access:

- Annotated match videos.
- CSV analysis data.
- JSON analysis results.
- Generated match reports.

---

# ⚙️ How It Works

The application follows a multi-stage Computer Vision pipeline.

## Phase 1: Project Setup

The application initializes the required Python libraries,
processing environment, model configurations, and temporary storage.

## Phase 2: Video Upload and Validation

The user uploads a tennis match video through Streamlit.

OpenCV reads the uploaded video and extracts:

- FPS
- Resolution
- Duration
- Total frame count

The video is validated before analysis begins.

## Phase 3: Object Detection and Player Tracking

OpenCV extracts frames from the uploaded video.

The frames are passed to YOLO for object detection.

YOLO identifies relevant objects and generates bounding boxes
with confidence scores.

ByteTrack then associates player detections across consecutive
frames to maintain tracking identities.

The application stores the detected positions and tracking
information for further analysis.

## Phase 4: Shot Classification

The shot classification module processes relevant player
frames and attempts to identify tennis shot categories.

A CNN-based model is used for classification when trained
weights are available.

The system can be extended with additional training data
to improve classification performance.

## Phase 5: Match Analysis and Results

The collected detection and tracking information is processed
to generate match statistics and visualizations.

The application then produces:

- Annotated video.
- Player tracking information.
- Ball movement visualizations.
- Match analytics.
- Downloadable results.

---

# 🏗️ System Architecture

The overall workflow follows this architecture:

```text
                 USER
                   |
                   |
          Upload Tennis Video
                   |
                   |
                   v
          STREAMLIT INTERFACE
                   |
                   |
                   v
          OPENCV VIDEO PROCESSING
                   |
                   |
          Video Frame Extraction
                   |
                   |
                   v
             YOLO DETECTION
                   |
          +--------+--------+
          |        |        |
          v        v        v
        Player   Tennis   Referee
       Detection  Ball   Detection
                  |
                  |
                  v
            BYTETRACK
                  |
                  |
          Player ID Tracking
                  |
                  |
                  v
          POST-PROCESSING
                  |
          +-------+--------+
          |                |
          v                v
     Ball Analysis    Player Analysis
          |                |
          +-------+--------+
                  |
                  v
          CNN SHOT CLASSIFICATION
                  |
                  |
                  v
          MATCH ANALYTICS
                  |
          +-------+--------+
          |                |
          v                v
     Annotated Video   Statistics
          |                |
          +-------+--------+
                  |
                  v
          STREAMLIT DASHBOARD
                  |
                  v
            FINAL RESULTS
