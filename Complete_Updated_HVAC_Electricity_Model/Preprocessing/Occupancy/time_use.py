import pandas as pd
INPUT_OCCUPANCY_FILE = '/Users/eshaanmital/HeatPumpProject/Energy_Use_digital_twin/houseOccupancy_VA.csv'
INPUT_ATUS_FILE = '/Users/eshaanmital/Downloads/TimeUse/ATUS_2019_VA.csv'
OUTPUT = 'houseOccupancy_VA_aggregated.csv'
HERE = os.path.dirname(os.path.abspath(__file__))



house_occ = pd.read_csv(os.path.join(HERE, 'Other_Inputs_Preprocessing', INPUT_OCCUPANCY_FILE))
atus = pd.read_csv(os.path.join(HERE, 'Other_Inputs_Preprocessing', INPUT_ATUS_FILE))
atus_hid_pid = atus[['HID', 'PID']].drop_duplicates()
house_occ = house_occ.merge(atus_hid_pid, on='PID', how='inner')
list_of_times = []
for i in range(24):
    list_of_times.append('t' + str(i))
house_ids = house_occ.groupby('HID')[list_of_times].agg('sum').reset_index()
house_ids.to_csv(os.path.join(HERE, 'Other_Inputs_Preprocessing', OUTPUT), index=False)

