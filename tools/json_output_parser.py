import json
import re

def extract_json_from_response(response_text):
    """Extracts and parses a valid JSON object from an LLM response.
    
    Parameters:
        response_text (str): The response text from the LLM.
        
    Returns:
        dict: Parsed JSON object if extraction is successful.
        None: If no valid JSON object is found.
    """
    try:
        # Find all text between curly braces, including nested structures
        # Start with the outermost pair of braces
        stack = []
        start = -1
        potential_jsons = []
        
        for i, char in enumerate(response_text):
            if char == '{':
                if start == -1:
                    start = i
                stack.append(char)
            elif char == '}':
                if stack:
                    stack.pop()
                    if not stack:  # We've found a complete JSON object
                        potential_jsons.append(response_text[start:i+1])
                        start = -1
        
        # Try to parse each potential JSON object
        for json_str in potential_jsons:
            try:
                # Clean the string - remove any trailing commas before closing braces
                json_str = re.sub(r',\s*}', '}', json_str)
                return json.loads(json_str)
            except json.JSONDecodeError:
                continue
                
        print("No valid JSON object found in the response.")
        return None
            
    except Exception as e:
        print(f"An error occurred: {e}")
        return None