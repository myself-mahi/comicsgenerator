import React, { useState } from "react";
import axios from "axios";

const ComicGenerator = () => {
  const [storyPrompt, setStoryPrompt] = useState("");
  const [story, setStory] = useState("");
  const [imagePrompt, setImagePrompt] = useState("");
  const [imageUrl, setImageUrl] = useState("");
  const [loading, setLoading] = useState(false);

  const generateStory = async () => {
    setLoading(true);
    try {
      const response = await axios.post("http://localhost:5000/generate_story", { prompt: storyPrompt });
      setStory(response.data.story);
    } catch (error) {
      console.error("Error generating story:", error);
    }
    setLoading(false);
  };

  const generateImage = async () => {
    setLoading(true);
    try {
      const response = await axios.post("http://localhost:5000/generate_image", { prompt: imagePrompt });
      setImageUrl(response.data.image_url);
    } catch (error) {
      console.error("Error generating image:", error);
    }
    setLoading(false);
  };

  return (
    <div className="container mx-auto p-6 text-center">
      <h1 className="text-3xl font-bold mb-4">AI Comic Generator</h1>
      <div className="mb-6">
        <input
          type="text"
          placeholder="Enter a story prompt"
          value={storyPrompt}
          onChange={(e) => setStoryPrompt(e.target.value)}
          className="border p-2 w-full mb-2"
        />
        <button
          onClick={generateStory}
          className="bg-blue-500 text-white px-4 py-2 rounded"
        >
          Generate Story
        </button>
        {story && <p className="mt-4 p-4 border">{story}</p>}
      </div>
      <div className="mb-6">
        <input
          type="text"
          placeholder="Enter an image prompt"
          value={imagePrompt}
          onChange={(e) => setImagePrompt(e.target.value)}
          className="border p-2 w-full mb-2"
        />
        <button
          onClick={generateImage}
          className="bg-green-500 text-white px-4 py-2 rounded"
        >
          Generate Image
        </button>
        {imageUrl && <img src={imageUrl} alt="Generated Comic" className="mt-4 max-w-full mx-auto" />}
      </div>
      {loading && <p>Loading...</p>}
    </div>
  );
};

export default ComicGenerator;
