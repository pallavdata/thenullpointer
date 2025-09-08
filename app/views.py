from django.shortcuts import render
from django.http import JsonResponse, HttpResponseBadRequest
import json
from . import predictor
from .predictor2 import predict_crop
from django.contrib.staticfiles import finders
import requests
from datetime import datetime, timedelta
from django.views.decorators.csrf import csrf_exempt
import matplotlib as mp
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import io
import base64


def home(request):
    return render(request, "home.html")


# main.py
import pandas as pd
import matplotlib.pyplot as plt

def plot_groundwater_data(file_path,state_input,district_input):
    try:
        df = pd.read_csv(file_path)
        states = sorted(df['state'].unique())
        print(", ".join(states))

        # state_input = input("\nEnter the state name: ").strip().upper()
        
        # Check if the entered state exists in the dataset
        if state_input not in df['state'].str.upper().unique():
            print(f"Error: State '{state_input.title()}' not found. Please check the spelling and try again.")
            return
            
        # Filter districts based on the selected state and display them
        districts = sorted(df[df['state'].str.upper() == state_input]['district'].unique())
        print(f"\nAvailable Districts in {state_input.title()}:")
        print(", ".join(districts))

        # Get user input for the district
        # district_input = input("\nEnter the district name: ").strip().upper()
        
        # Check if the entered district exists within the selected state
        if district_input not in df[df['state'].str.upper() == state_input]['district'].str.upper().unique():
             print(f"Error: District '{district_input.title()}' not found in the state '{state_input.title()}'.")
             return

        # Filter the DataFrame to get data for the chosen state and district.
        # .copy() is used to avoid SettingWithCopyWarning.
        filtered_df = df[(df['state'].str.upper() == state_input) & (df['district'].str.upper() == district_input)].copy()

        # Check if any data exists for the selected location
        if filtered_df.empty:
            print(f"No data found for {district_input.title()}, {state_input.title()}.")
            return

        # Convert the 'date' column from string to datetime objects for proper plotting
        filtered_df['date'] = pd.to_datetime(filtered_df['date'], format='%d-%m-%Y')

        # Handle cases with multiple readings on the same day by calculating the mean.
        # This ensures each date has a single data point.
        daily_data = filtered_df.groupby('date')['groundwater_level'].mean().reset_index()

        # Sort the data chronologically
        daily_data = daily_data.sort_values(by='date')

        # --- Displaying the data in the console ---
    
        print("--------------------------------------------------\n")


        # --- Plotting the data ---
        plt.style.use('seaborn-v0_8-whitegrid')  # Use a nice style for the plot
        plt.figure(figsize=(14, 7))  # Create a figure with a specific size for better readability
        
        plt.plot(daily_data['date'], daily_data['groundwater_level'], marker='o', linestyle='-', color='#1f77b4', label='Groundwater Level')
        
        # Add titles and labels to make the graph informative
        plt.title(f'Groundwater Level Over Time in {district_input.title()}, {state_input.title()}', fontsize=16, fontweight='bold')
        plt.xlabel('Date', fontsize=12)
        plt.ylabel('Groundwater Level (meters)', fontsize=12)
        
        # Rotate date labels on the x-axis for better visibility
        plt.xticks(rotation=45)
        
        # Add a grid and legend
        plt.grid(True, which='both', linestyle='--', linewidth=0.5)
        plt.legend()
        
        # Adjust plot to prevent labels from being cut off
        plt.tight_layout()

        return plt

    except FileNotFoundError:
        print(f"Error: The file '{file_path}' was not found. Please ensure it's in the same directory as the script.")
    except Exception as e:
        print(f"An unexpected error occurred: {e}")

def show_graph(request, state, district):
    file_path = 'app/Static/water_level_data.csv'
    state_input = state.strip().upper()
    district_input = district.strip().upper()
    fig = plot_groundwater_data(file_path,state_input,district_input)


   # Save to in-memory buffer
    buffer = io.BytesIO()
    fig.savefig(buffer, format='png')
    buffer.seek(0)  # Reset buffer position

    # Encode to base64
    image_png = buffer.getvalue()
    graph = base64.b64encode(image_png).decode('utf-8')
    buffer.close()  # Free memory
    fig.close()

    # Pass to template
    context = {'graph': graph}
    return render(request, 'metadata.html', context)


def show_data(request, state, district):
    context = {}
    json_path = finders.find('district_mean_values.json')
    json_path2 = finders.find('water_use_by_location.json')
    if json_path:
        with open(json_path, 'r') as f:
            data = json.load(f)
        for i in data:
            if i["state"].lower() == state.lower() and i["district"].lower() == district.lower():
                context["waterlevel"] = round(i["mean_groundwater_level"], 4)
                context["rainfall"] = round(i["mean_rainfall_mm"], 4)
                context["ph"] = round(i["mean_ph"], 4)
                context["hardness"] = round(i["mean_hardness_mg_L"], 4)
    if json_path2:
        with open(json_path2, 'r') as f:
            data2 = json.load(f)
            print(data2)
        try:
            water_quality = data2[state][district]
        except:
            water_quality = []
        context["water_quality"] = ",".join(water_quality)
    try:
        now = datetime.now()
        previous_day = now-timedelta(days=1)
        data = requests.post("https://indiawris.gov.in/Dataset/Ground%20Water%20Level", params={
            "stateName": state, "districtName": district, "agencyName": "CGWB", "startdate": previous_day.strftime("%Y-%m-%d"), "enddate": now.strftime("%Y-%m-%d"), "page": "0", "size": "1000"})
        json_data = data.json()
        json_data_data = json_data["data"]
        data_level = json_data_data[0]["dataValue"] - \
            json_data_data[-1]["dataValue"]

        context["data_level"] = round(data_level, 2)
        context["recharge_rate"] = round(
            data_level*100/json_data_data[0]["dataValue"], 2)
    except:
        print("error")
    return JsonResponse(context)


@csrf_exempt
def predict_api(request):
    if request.method != 'POST':
        return HttpResponseBadRequest("Invalid request method.")

    try:
        data = json.loads(request.body)
        state = data.get('state')
        district = data.get('district')

        if not all([state, district]):
            return HttpResponseBadRequest("Missing 'state' or 'district' in request.")

        results = predictor.get_automated_prediction(state, district)
        return JsonResponse(results)

    except ValueError as e:
        return HttpResponseBadRequest(str(e))
    except Exception as e:
        return JsonResponse({'error': f'An unexpected error occurred: {str(e)}'}, status=500)


@csrf_exempt
def crop_prediction_view(request):
    """
    Handles GET and POST requests for crop predictions, returning JSON data.
    """
    if request.method == 'POST':
        try:
            # Get data from the POST request form
            gw_level = float(request.POST.get('groundwater_level', 0))
            rainfall = float(request.POST.get('rainfall_mean_mm', 0))
            soil_moisture = float(request.POST.get('soil_moisture', 0))

            # Store user input
            input_data = {
                'groundwater_level': gw_level,
                'rainfall_mean_mm': rainfall,
                'soil_moisture': soil_moisture
            }

            # Call the prediction function
            prediction_result = predict_crop(input_data)
            print("prediction_result", prediction_result)

            return JsonResponse({"result": prediction_result}, status=200)

        except (ValueError, TypeError):
            return JsonResponse({'error': 'Invalid input. Please enter valid numbers.'}, status=400)

    # For GET requests, return an empty or instructional response
    return JsonResponse({'message': 'Send a POST request with groundwater_level, rainfall_mean_mm, and soil_moisture.'})
