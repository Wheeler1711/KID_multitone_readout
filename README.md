# KID_multitone_readout

# Configuration (do this before starting)

Settings that depend on the setup or the experiment are read from `readout_config.toml` in this directory when `mr.readout()` starts. Before your first run on a machine, copy the example and edit it:
```
cp readout_config_example.toml readout_config.toml
```
At the start of each new experiment, check `data_dir` (where data is saved). Also check `lo_freq`, `mode`, `downsample`, the RFSoC address `ctrl` and the lab brick attenuator serial numbers whenever the hardware changes. `{date}` in `data_dir` is replaced with today's date (e.g. `~/multitone_data/{date}` -> `~/multitone_data/20261211`). `readout_config.toml` is not tracked by git, so each machine keeps its own. If the file is missing, the defaults in `DEFAULT_CONFIG` at the top of `multitone_readout.py` are used.

Any setting can also be overridden for one session, e.g. `mr.readout(data_dir = "/data2/{date}_new_array/")`.

Getting started

first cd into the KID_multitone_readout directory

then start python by typing 
```
python

import multitone_readout as mr
readout = mr.readout()
help(readout)
Press Q to exit
readout.vna_sweep() # default LO +/- 450 MHz with 1001 tones, or e.g. readout.vna_sweep(400e6,1200e6, n_tones = 41) (power is distributed between tones)
readout.input_attenuator.set_attenuation(0); # May vary depending on the setup, in the first time the input attenuator was bypassed  
readout.output_attenuation.set_attenuation(25); # May vary depending on the setup 
readout.find_resonators() # Select smoothing for the baseline removal and press Q (opens a new window)
readout.res_class # to inspect res_class
readout.save_res_class()
readout.mask_collisions(1e6)
readout.save_res_class()
readout.write_resonator_tones()
readout.iq_sweep(span = 200e3)
# if the power is too high turn down input attenuator
readout.input_attenuator.set_attenuation(10)
readout.iq_sweep()
readout.retune_resonators(find_min = True)
readout.iq_sweep()
readout.power_sweep(20,0,2,span = 200e3,npts = 201) # This does not work if input attenuator is not used 
readout.dac_power_sweep(20, 0, 2) # Directly scaling the FPGA generated waveform # Use this, input and output powers should match to obtain the best S21
readout.fit_power_sweep()
readout.tune_powers()
```


If you need to restart the code you can get back to the same setting using the following
```
import multitone_readout as mr
readout = mr.readout()
readout.load_res_class() # also restores the normalizing amplitudes from power tuning
readout.write_resonator_tones()
readout.iq_sweep()
readout.retune_resonators(find_min = True)
```

If you want to clear the resonator list and start over
```
readout.res_class = resonator_class.resonators_class([])
```

If you want to load a previous list of resonators 
```
readout.res_class = np.load("YYMMDD_HHMMSS_resonators.csv");
```

If you want to change the save directory after reloading and adjusting the list of resonators 
```
print(readout.data_dir) # shows the existing save directory
readout.set_data_dir("/place_the_new_path_here/") # creates it if needed
```

# Finding resonators

# Tuning powers

We want to try scale the tone powers so that they will all have the same non-linearity parameter (so that they are all the same power away from bifurcation). 
It will output normalizing_amplitudes to be used when writing the daq waveform. 

Step 1. Take a power sweep. -You want to take a power sweep. This is an iq sweep at a range of power levels going from reasonably below bifurcation for every resonator to above bifurcation for every resonator.

```
readout.power_sweep(20,0,2) # max_attenuation, min_attenuation, attenuation_step
```

Step 2. Fit the nonlinearity parameter and choose power levels.

Now you want to fit the nonlinearity parameter as a function of power.

```
readout.fit_power_sweep() 
```
Now you want to display the data and correct any bad fit

```
readout.tune_powers()
```


Fitting is done both in magnitude space currently, It will try to set the tone powers so that all of the resonators will all bifurcate at the same power as set by your digital attenuator.

Since the fitting never works perfectly, after the data have been analyzed an interactive plot will pop up. You can scroll through the resonators by pushing the left and right arrows on the keyboard and you can change the plotted power level by pushing the up and down arrows on the keyboard. If you see that the program has chosen the wrong power you can override that choice by either holding shift and right clicking on the bottom plot where you would like the chosen power to be or you can hold shift and press enter to choose the currently displayed power level as the chosen power level. A screenshot of this interface is shown below.


# Taking streaming data
Monitor/Take stream data 
```
readout.monitor(); # If you want to see roughly what's going on
readout.take_noise_data(downsampling = 1); # Saves the downsampled data. When downsampling = 1, the sample rate is 250 kS/s
```

# Polcal - rotation only 
The alignment of the source is very important! If the source is on the XY stage (even if you would not do beam mapping) please set the XY stage first to home and reset it to (0, 0). It is very easy to loose the coordinates. 

Currently, you need to import the polcal class into your python terminal and give it the readout class

```
from detchar import polcal_mkid as polcal
import numpy as np
polcal_sweeper = polcal.PolcalSteppedSweep(readout,fine_span = 300e3,angle_deg_list = np.linspace(0,360,360//5+1),num_lockin_periods = 50) #five degree steps
polcal_sweeper.get_polcal(filename_suffix = "_5_degree_spacing",iq_sweep_all = False, downsampling=250) # Downsampling is a new feature
# Do not change this directory name afterwards, calibration routine may break 
```

If you need to reinitialize the polcal_sweeper, you have to close the connection to the function generator
```
polcal_sweeper.source.fg.close()
import importlib # if you changed the code otherwise skip this and the next line
importlib.reload(polcal)
polcal_sweeper = polcal.PolcalSteppedSweep(readout,fine_span = 300e3,angle_deg_list = np.linspace(0,360,360//5+1),num_lockin_periods = 50)
# Do not change this directory name afterwards, calibration routine may break 
```

If you want to only move the polarizer, for example 30 degrees
```
polcal_sweeper.grid_motor.move_absolute(30, wait = True) 
```

# Polcal - rotation and XY mapping 
The alignment of the source is very important! Please set home_xy =True to make sure you don't loose the coordinates. 
```
from detchar import polcal_mkid as polcal
xy_list = polcal.make_xy_list(340, 350, 11, 5) # (x_center (mm), y_center (mm), npts, step (mm))
grid_angle = 0; # Set the polarization angle (deg)
polcal_sweeper = polcal.BeamMapSingleGridAngle(readout, xy_list, grid_angle, filename_suffix = "_xy_0deg_5mm_step", home_xy = True, num_lockin_periods = 50, wait_s = 1) # Default wait_s = 0.1 seconds
# Do not change this directory name afterwards, calibration routine may break 
polcal_sweeper.acquire(downsampling=250) # Downsampling is a new feature
```
If you want to move the xy-stage in absolute coordinates (mm) referenced to "home" (0, 0)
```
polcal_sweeper.xy.move_absolute(340, 350, 5, 5);
```

# Calibrate and average polcal data 
```
# Multitone readout measures 250 kS/s
# Calibration routine reduces it to 1 kS/s
# Folder needs to be inerted manually in the code 
#
python calibrate_polcal.py 
```

# Enable TTL and check inputs and outputs
```
pktsrcsel.py udp://10.0.15.11 timestamp=ENABLED                    # Enables timestamp 
eidtest.py --ctrl=udp://10.0.15.11 -d | grep -e riseen -e fallen   # Gives the IDs for fallng and rising edge trigger signals
# fallen = 2147483648
# riseen = 3221225472
regrw.py udp://10.0.15.11 0x06000038=0xffffffff 0x0600003c=0xffffffff
```

# Reset rfsoc in linux (for example after power outage) 
```
busybox telnet 192.168.4.11            # log in to Raspberry pi
  login: root
  echo 0 > /sys/class/gpio/gpio5/value 
  echo 1 > /sys/class/gpio/gpio5/value # Reset Raspberry pi remotely 
busybox telnet 192.168.6.11            # log in to rfsoc (not necessary, Raspberry pi controls rfsoc)

# Start-up commands for FPGA and Raspberry PI 
# (the regrw, ncoconf and pktsrcsel commands below are now run automatically by mr.readout())
regrw.py udp://10.0.15.11 0x08000018=0x6a777787 0x08000048=0x5154 0x08000050=0xf25af2a5  0x09000018=0x67777701
ncoconf.py udp://10.0.15.11 .DAC=896e6 .ADC=-896e6
pktsrcsel.py udp://10.0.15.11 sproc=ENABLED    #enable the averaging timestream  
busybox telnet 192.168.4.11 3021       # look at rfsoc in linux console
ping 192.168.6.11                      # Check connection


ifconfig eno2:1 192.168.30.21/24 up    # Connect XY stage via Ethernet 
ping 192.168.30.100                    # Check connection

busybox telnet 192.168.0.231           # Remote connect to power connectors
ps 1                                   # Set all ports to 1 or 0 (ON or OFF)
pset 5 1                               # Set one port to 1 or 0
pset 6 1
pset 17 1                              # etc.
logout
# More commands can be found in: 
# https://static1.squarespace.com/static/54d27fb4e4b024eccdd9e569/t/6259cbade66b71218d8284ed/1650052014555/1094_NPStartup_V14.pdf


```
# Bluefors temperature controller (bath temperature)
The Bluefors temperature controller is at the link-local address 169.254.174.7 on the switch connected to `eno2np1`. To talk to it, this computer also needs an address in 169.254.0.0/16 on that port. Otherwise the controller's replies don't come back, even though both are on the same switch.

Make it permanent (`eno2np1` is managed by the NetworkManager connection `intranet`):
```
sudo nmcli con mod intranet +ipv4.addresses 169.254.10.20/16
sudo nmcli con up intranet                 # apply now (briefly drops eno2np1: XY stage, power strip)
nmcli -g ipv4.addresses con show intranet  # should list 192.168.0.20/20 and 169.254.10.20/16, then it survives a reboot
```
To add it only until the next reboot, use `sudo ip addr add 169.254.10.20/16 dev eno2np1` instead. Check the connection with:
```
ping -c 3 169.254.174.7
curl -s http://169.254.174.7:5001/system   # should say "type": "Bluefors TC"
```

Set `bluefors_tc_ip = "169.254.174.7"` in `readout_config.toml`, then in python:
```
readout.bath_temperature_controller.get_temp()       # K, channel bluefors_tc_channel (7 = MXC)
readout.bath_temperature_controller.get_temp_mK()
readout.bath_temperature_controller.set_temp(0.150)  # PID setpoint in K on heater bluefors_tc_heater (4 = MXC-heater)
readout.bath_temperature_controller.get_heaters()    # settings of all heaters
```
Heaters 1-3 are the heat switches and the still heater. The driver refuses to change them unless `allow_fridge_heaters = True` is passed.

# Cryo-con 22C temperature controller (blackbody)
The blackbody temperature is read and controlled by a Cryo-con 22C. It is on Ethernet at 192.168.1.5 (port 5000), on the same switch as `eno2np1` (192.168.0.20/20), and that is the default `cryocon_address`. Check it with `ping 192.168.1.5`. If it can't be reached when the readout starts, the readout prints a warning and `BB_temperature_controller` is None.

Other connections, set with `cryocon_address` in `readout_config.toml` (`""` for none):
- GPIB: `"GPIB0::12::INSTR"` (needs a GPIB adapter on this computer)
- USB: the serial port it shows up as, e.g. `"/dev/ttyUSB0"` (check with `ls -l /dev/serial/by-id/`). The baud rate is 9600, which must match the setting on the instrument.

Then in python:
```
readout.BB_temperature_controller.identify()           # *IDN?, check the connection
readout.BB_temperature_controller.get_temp()           # input cryocon_channel, in the units set on the instrument (K)
readout.BB_temperature_controller.set_temp(20)         # setpoint of loop cryocon_loop
readout.BB_temperature_controller.turn_heater_on()     # CONTROL: engage the loops
readout.BB_temperature_controller.get_heater_output()  # % of full scale
readout.BB_temperature_controller.turn_heater_off()    # STOP
```
`set_temp` refuses setpoints above `cryocon_max_temp` when it is not 0.

# Cryomech compressor (pulse tube)
The CPA compressor is controlled over Modbus TCP (port 502). Its IP is set on its front panel (169.254.174.10, on the link-local network of `eno2np1`, see the Bluefors section). Set `compressor_ip` in `readout_config.toml`, then:
```
readout.compressor.get_data()   # state, helium/coolant/oil temperatures, pressures, motor current, hours
readout.compressor.turn_off(wait = True)
readout.compressor.turn_on(wait = True)
readout.take_noise_set(compressor_off = True)   # stream with the compressor off, turned back on afterwards
```

# Remote view of Linux using RealVNC Viewer (Windows Powershell)
```
vncserver -geometry 1800x1000 :3
```


# Move large folders from Linux to Windows
```
# ----- On Linux ----- 

# list all files with '*cal.p' extension in a folder
ls -l folder_name

# Check free space available in tmp folder 
df -h /tmp/ 

# Create a zip file to temporary /tmp/ folder (all files with '*cal.p' extension) 
zip -r /tmp/folder_name.zip folder_name/*_cal.p

# Check the size of the created zip file 
du -ms /tmp/folder_name.zip 

# ----- On Windows Powershell ----- 
# Connect SSH
ssh -l pcuser 687hawc

# Go to the folder where you want to copy the .zip folder 
PS Z:> scp pcuser@687hawc:/tmp/folder_name.zip ./ 


# ----- On Linux ----- 
# Check how much space available in /tmp/ folder
df -h /tmp/

# /tmp/ folder is not large, you might need to remove folders at some point 
rm -vi /tmp/folder_name.zip 
```

# Mount an external hard drive
```
df -h           # Lists mounted devices 
sudo fdisk -l   # Lists entries to the disks 

# Be sure you found the correct path to the correct hard drive, then:
sudo mount /dev/sdc1 /media/mybook25ED
df -h          # Lists mounted devices
```

# Unmount the external hard drive
```
sudo umount /media/mybook25ED
```

# Useful general commands 
```
lsusb                        # lists all USB devices 
df -T                        # shows available and used memory, FPGA output 250 kS/s, so space can run out
nmcli device show            # lists all devices connected
df /                         # returns the recycling bin location, in our case ~./dev/nvme0n1p2
sudo debugfs dev/nvme0n1p2   # opens debugfs 
lsdel                        # lists deleted files
q                            # exits debugfs
cp xxx.txt /tmp/xxx.txt      # copy to a temporary folder 
```

# To Do list
Gui for configure

print(readout.res_class)

plot show current res_class

choosable non-linearity parameter tune_powers()

instruction on plot for tune_powers()

in polcal.BeamMapSingleGridAngle(): home_xy == True -> Setting leaves the code hanging sometimes 


