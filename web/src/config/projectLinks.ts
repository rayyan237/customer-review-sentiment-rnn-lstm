/**
 * Update these URLs with your live links before deploying to Vercel
 * (or set NEXT_PUBLIC_* environment variables in Vercel Project Settings).
 */
export const PROJECT_LINKS = {
  githubRepo:
    process.env.NEXT_PUBLIC_GITHUB_URL ||
    "https://github.com/YOUR_USERNAME/customer-review-sentiment-rnn-lstm",
  youtubeVideo:
    process.env.NEXT_PUBLIC_YOUTUBE_URL ||
    "https://www.youtube.com/watch?v=YOUR_VIDEO_ID",
  linkedinPost:
    process.env.NEXT_PUBLIC_LINKEDIN_URL ||
    "https://www.linkedin.com/in/YOUR_PROFILE",
  reportPath: "/report",
  presentationPath: "/presentation",
  authorName: process.env.NEXT_PUBLIC_AUTHOR_NAME || "Deep Learning Semester Project",
  instructorName: process.env.NEXT_PUBLIC_INSTRUCTOR_NAME || "Course Instructor",
};

export function isPlaceholderUrl(url: string): boolean {
  return (
    url.includes("YOUR_USERNAME") ||
    url.includes("YOUR_VIDEO_ID") ||
    url.includes("YOUR_PROFILE")
  );
}
