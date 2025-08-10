#!/bin/bash
echo "Setting up AI-Comic-Generator..."
cd backend && pip install -r requirements.txt &
cd frontend && npm install &
echo "Setup complete. Run backend with 'python app.py' and frontend with 'npm start'."
