import streamlit as st
import requests

st.title("Book Recommendation System")
st.write("Enter a user ID to get personalized book recommendations.")

with st.sidebar:
    st.title("Book Recommendation System")
    user_id = st.number_input("User ID", min_value=0, step=1, value=276725)
    num_recommendations = st.number_input("Number of Recommendations", min_value=1, max_value=20, value=10)
    page = st.radio("Navigation", ["Hybrid (LightGBM + Faiss)", "Faiss", "SVG"])


if page == "Hybrid (LightGBM + Faiss)":
    if st.button("Get Recommendations"):
        try:
            # Prepare the request payload
            payload = {
                "user_id": str(user_id),
                "num_recommendations": int(num_recommendations)
            }

            # Make POST request to FastAPI endpoint
            response = requests.post("http://127.0.0.1:8000/recommend/hybrid/", json=payload)

            # Check response
            if response.status_code == 200:
                data = response.json()
                recommendations = data["recommended_items"]
                scores = data["scores"]

                # Display results
                st.success("Recommendations fetched successfully!")
                for i, (title, score) in enumerate(zip(recommendations, scores), 1):
                    st.write(f"{i}. **{title}** (Score: {score:.2f})")
            elif response.status_code == 404:
                st.error("User not found. Please enter a valid user ID.")
            elif response.status_code == 400:
                st.error("Invalid input. User ID must be an integer.")
            else:
                st.error(f"Error: {response.status_code} - {response.text}")
        except requests.exceptions.RequestException as e:
            st.error(f"Failed to connect to the recommendation service. Error: {e}")

elif page == "Faiss":
    if st.button("Get Recommendations"):
        try:
            # Prepare the request payload
            payload = {
                "user_id": str(user_id),
                "num_recommendations": int(num_recommendations)
            }

            # Make POST request to FastAPI endpoint
            response = requests.post("http://127.0.0.1:8000/recommend/faiss/", json=payload)

            # Check response
            if response.status_code == 200:
                data = response.json()
                recommendations = data["recommended_items"]
                scores = data["scores"]

                # Display results
                st.success("Recommendations fetched successfully!")
                for i, (title, score) in enumerate(zip(recommendations, scores), 1):
                    st.write(f"{i}. **{title}** (Score: {score:.2f})")
            elif response.status_code == 404:
                st.error("User not found. Please enter a valid user ID.")
            elif response.status_code == 400:
                st.error("Invalid input. User ID must be an integer.")
            else:
                st.error(f"Error: {response.status_code} - {response.text}")
        except requests.exceptions.RequestException as e:
            st.error(f"Failed to connect to the recommendation service. Error: {e}")

elif page == "SVG":
    if st.button("Get Recommendations"):
        try:
            # Prepare the request payload
            payload = {
                "user_id": str(user_id),
                "num_recommendations": int(num_recommendations)
            }

            # Make POST request to FastAPI endpoint
            response = requests.post("http://127.0.0.1:8000/recommend/svg/", json=payload)

            # Check response
            if response.status_code == 200:
                data = response.json()
                recommendations = data["recommended_items"]
                scores = data["scores"]

                # Display results
                st.success("Recommendations fetched successfully!")
                for i, (title, score) in enumerate(zip(recommendations, scores), 1):
                    st.write(f"{i}. **{title}** (Score: {score:.2f})")
            elif response.status_code == 404:
                st.error("User not found. Please enter a valid user ID.")
            elif response.status_code == 400:
                st.error("Invalid input. User ID must be an integer.")
            else:
                st.error(f"Error: {response.status_code} - {response.text}")
        except requests.exceptions.RequestException as e:
            st.error(f"Failed to connect to the recommendation service. Error: {e}")