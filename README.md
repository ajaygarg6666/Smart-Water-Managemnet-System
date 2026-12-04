<div align="center">

# 💧 Smart Water Management System

### IoT-Based Smart Water Monitoring & Management Platform

A full-stack IoT solution for real-time water monitoring, leak detection, automated irrigation, and remote device control using a modern web dashboard and mobile application.

![React](https://img.shields.io/badge/React-61DAFB?style=for-the-badge&logo=react&logoColor=black)
![React Native](https://img.shields.io/badge/React_Native-20232A?style=for-the-badge&logo=react&logoColor=61DAFB)
![Node.js](https://img.shields.io/badge/Node.js-339933?style=for-the-badge&logo=nodedotjs&logoColor=white)
![Express](https://img.shields.io/badge/Express-black?style=for-the-badge&logo=express)
![MongoDB](https://img.shields.io/badge/MongoDB-4EA94B?style=for-the-badge&logo=mongodb&logoColor=white)
![ESP32](https://img.shields.io/badge/ESP32-IoT-red?style=for-the-badge)

</div>

---

# 📖 Overview

Smart Water Management System is an IoT-powered platform that enables users to monitor water usage, control irrigation remotely, detect leaks, visualize sensor data in real-time, and receive instant alerts.

The project consists of:

- 🌐 Web Dashboard
- 📱 Mobile Application
- ⚙️ Backend APIs
- 📡 IoT Hardware (ESP32 + Sensors)

---

# ✨ Features

## 🌐 Web Dashboard

- Real-time sensor monitoring
- Interactive analytics dashboard
- Water consumption visualization
- Device management
- Pump & valve control
- User authentication
- Live alerts & notifications

---

## 📱 Mobile Application

- Monitor water level remotely
- Control irrigation system
- Receive instant notifications
- View historical water usage
- Real-time device status

---

## ⚙️ Backend

- REST APIs
- JWT Authentication
- MongoDB Database
- Device Management
- Sensor Data APIs
- Notification Service

---

## 📡 IoT System

- ESP32
- Water Flow Sensor
- Soil Moisture Sensor
- Temperature Sensor
- Relay Module
- WiFi Communication

---

# 🏗️ System Architecture

```
              IoT Sensors
                    │
                    ▼
              ESP32 Controller
                    │
              WiFi Communication
                    │
                    ▼
              Node.js Backend
                    │
          ┌─────────┴─────────┐
          ▼                   ▼
     MongoDB Database     REST APIs
          │                   │
          ▼                   ▼
     Web Dashboard      Mobile App
```

---

# 📸 Project Preview

## 🌐 Web Dashboard

<p align="center">

<img src="assets/web/dashboard.png" width="800"/>

</p>

---

## 📱 Mobile Screens

<p align="center">

<img src="assets/mobile/home.png" width="220"/>
<img src="assets/mobile/dashboard.png" width="220"/>
<img src="assets/mobile/control.png" width="220"/>

</p>

---

## 📊 Analytics

<p align="center">

<img src="assets/web/analytics.png" width="800"/>

</p>

---

## 🌱 Irrigation Control

<p align="center">

<img src="assets/web/control.png" width="800"/>

</p>

---

## ⚡ Device Monitoring

<p align="center">

<img src="assets/web/devices.png" width="800"/>

</p>

---

# 🎥 Demo

<p align="center">

<img src="assets/demo.gif"/>

</p>

---

# 🛠️ Tech Stack

| Category | Technologies |
|-----------|--------------|
| Frontend | React.js |
| Mobile | React Native |
| Backend | Node.js, Express.js |
| Database | MongoDB |
| IoT | ESP32 |
| APIs | REST APIs |
| Authentication | JWT |
| Version Control | Git & GitHub |

---

# 🚀 Folder Structure

```
Smart-Water-Management-System

├── backend
│
├── frontend
│
├── mobile
│
├── hardware
│
├── assets
│   ├── demo.gif
│   ├── web
│   └── mobile
│
└── README.md
```

---

# ⚙️ Installation

## Clone Repository

```bash
git clone https://github.com/ajaygarg6666/Smart-Water-Managemnet-System.git

cd Smart-Water-Managemnet-System
```

---

## Backend

```bash
cd backend

npm install

npm run dev
```

---

## Frontend

```bash
cd frontend

npm install

npm start
```

---

## Mobile

```bash
cd mobile

npm install

npx react-native run-android
```

---

# 🌍 Future Improvements

- AI Water Consumption Prediction
- Weather-based Irrigation
- SMS Alerts
- Voice Assistant
- Smart Scheduling
- Multi-device Support
- Water Quality Monitoring

---

# 👨‍💻 Contributors

**Ajay Garg**

Computer Engineering Student

Full Stack Developer

IoT Developer

---

# ⭐ Support

If you like this project,

⭐ Star this repository

🍴 Fork it

🤝 Contribute

---

# 📄 License

This project is licensed under the MIT License.

## Research

The `research/` folder contains the plant water-need classifier research (experiments,
training runs, metadata and reports), imported from
[nishtha418/SWaMS-India-Plant-Water-Classifier](https://github.com/nishtha418/SWaMS-India-Plant-Water-Classifier).
See `research/README.md` for details.
