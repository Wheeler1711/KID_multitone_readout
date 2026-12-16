import importlib
import matplotlib.pyplot as plt
import numpy as np
import qsghw.core.helpers as corehelpers
import qsghw.fpgaip.helpers as fpgaiphelpers
import qsghw.misc.windows as windows
import qsghw.core.packetparser as packetparser
#import packetparser as packetparser # This is for begugging only! 
import qsghw.core.interfaces as interfaces
import time
import subprocess
#from submm.instruments import hp83732a as hp
#from submm.instruments import BNC845 as bnc
#from submm.instruments import anritsu_mg3691a as an
#from submm.instruments import weinchel8310 as weinchel
from submm.lab_brick import core as corelabbrick
#from submm.instruments import cryocon22C as cc
import resonator_class as res_class
from submm.KIDs import find_resonances_interactive as find_res
from submm.KIDs import calibrate as cal
from submm.KIDs import analyze_multitone as am
from submm.KIDs.res import fitting as res_fit
from submm.KIDs.res import sweep_tools as tune_resonators
import os
import data_io as data_io
import glob
from tqdm import tqdm
from scipy import signal
from scipy import interpolate
yeses = ['yes','y']
import sys
import re
import rfnco as rfnco
from matplotlib.animation import FuncAnimation
from scipy import signal # Added by AnV on 01/19/2024 for downsampling data before saving it 
try:
    import tomllib
except ModuleNotFoundError: # python < 3.11
    import tomli as tomllib

# Settings that change between setups or experiments. These are the fallback values; put the
# values for this machine in readout_config.toml (see readout_config_example.toml).
DEFAULT_CONFIG = {
    "ctrl": "udp://10.0.15.11",
    "data_dir": "~/multitone_data/{date}", # {date} is replaced with today's date, e.g. 20261211
    "lo_freq": 896e6,
    "mode": "normal", # 'normal' or 'ttl'
    "downsample": 256, # number of samples averaged on the FPGA (sproc)
    "input_attenuator_serial": 11874, # lab brick on the input of the detectors
    "output_attenuator_serial": 11875, # lab brick on the output of the detectors
    "bluefors_tc_ip": "", # Bluefors temperature controller, "" for none (e.g. "169.254.174.7")
    "bluefors_tc_channel": 7, # thermometer channel read by readout.bath_temperature_controller.get_temp()
    "bluefors_tc_heater": 4, # heater used by readout.bath_temperature_controller.set_temp()
    "cryocon_address": "192.168.1.5", # Cryo-con 22C blackbody temperature controller, "" for none
                                      # (an IP address, "GPIB0::12::INSTR" or "/dev/ttyUSB0")
    "cryocon_channel": "A", # input read by readout.BB_temperature_controller.get_temp()
    "cryocon_loop": 1, # control loop set by readout.BB_temperature_controller.set_temp()
    "cryocon_max_temp": 0, # set_temp() refuses setpoints above this (K), 0 for no limit
    "compressor_ip": "", # Cryomech CPA compressor (pulse tube) on Modbus TCP, "" for none (e.g. "169.254.174.10")
}
DEFAULT_CONFIG_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "readout_config.toml")

def load_config(config_file = None):
    '''
    Return DEFAULT_CONFIG updated with the values in config_file
    (default readout_config.toml next to this file, skipped if it does not exist)
    '''
    config = dict(DEFAULT_CONFIG)
    path = config_file if config_file is not None else DEFAULT_CONFIG_FILE
    if os.path.exists(path):
        with open(path, "rb") as f:
            file_config = tomllib.load(f)
        unknown = sorted(set(file_config) - set(DEFAULT_CONFIG))
        if unknown:
            print("Warning: unknown settings in %s ignored: %s" % (path, ", ".join(unknown)))
        config.update({key: value for key, value in file_config.items() if key in DEFAULT_CONFIG})
        print("loaded config from " + path)
    elif config_file is not None:
        raise FileNotFoundError(path)
    else:
        print("no config file at %s, using defaults" % path)
    return config

class readout(object):

    def __init__(self,connect_rfsoc = True, config_file = None, data_dir = None, lo_freq = None, ctrl = None,
                 mode = None, downsample = None, input_attenuator_serial = None, output_attenuator_serial = None):
        '''
        readout class for interfacing with RFSOC firmware
        Settings come from (highest priority first): the keyword arguments here,
        the config file (default readout_config.toml next to this file), DEFAULT_CONFIG
        e.g. readout(data_dir = "/data2/20261215_new_array/")
        General procedue might be
        readout.vna_sweep(start,stop)
        readout.find_resonators()
        readout.write_resonator_tones()
        readout.iq_sweep()
        readout.power_sweep()
        readout.fit_power_sweep()
        readout.tune_powers()
        readout.write_resonator_tones()
        readout.iq_sweep()
        readout.input_attenuator.set_attenuation()
        readout.retune_resonators()
        readout.take_noise_set()
        To debug software without connecting to RFSOC set connect_rfsoc = False
        '''
        self.config = load_config(config_file)
        overrides = dict(data_dir = data_dir, lo_freq = lo_freq, ctrl = ctrl, mode = mode, downsample = downsample,
                         input_attenuator_serial = input_attenuator_serial,
                         output_attenuator_serial = output_attenuator_serial)
        self.config.update({key: value for key, value in overrides.items() if value is not None})

        #self.ctrl = "tcp://192.168.0.128"
        #self.mode = 'normal'#'ttl' #'ttl' or 'normal'
        self.average = True
        self.mode = self.config["mode"] #'ttl' or 'normal'
        self.downsample = int(self.config["downsample"])
        self.data_rate = 250000 # default only used when connect_rfsoc = False, otherwise calculated from firmware below
        self.ctrl = self.config["ctrl"]
        self.lo_freq = float(self.config["lo_freq"])
        self.window_type = "roach2"
        #self.window_type = "hft70-1024"
        self.merge = 256
        self.decimate = 1 
        self.amp = 0.4
        self.output = "FINEDDC" 
        self.data = "Auto"
        self.open_data = True
        self.quiet = True
        self.insane = False
        self.regaccess = False
        self.show_access = False
        self.debug = False
        self.verbose = False
        self.group = 0
        self.fshift = -22
        self.pshift = 0
        self.qshift = -16
        self.pktsize = 8192
        self.tag = None
        self.frequencies = [-19.875*10**6,-50*10**6]
        self.amplitude = 0.4
        #self.lo = hp.synthesizer()
        #self.lo = an.synthesizer()
        self.data = self.ctrl
        self.iq_sweep_data = None
        self.iq_sweep_data_corr = None #IQ sweep data with cabel delay removed
        self.iq_sweep_data_old = None
        #self.input_attenuator = weinchel.attenuator('GPIB0::8::INSTR') #input to detectors, output of fpga
        #self.output_attenuator = None#weinchel.attenuator()
        self.input_attenuator = corelabbrick.Attenuator(0x41f,0x1208,self.config["input_attenuator_serial"]) #input of detectors
        self.output_attenuator = corelabbrick.Attenuator(0x41f,0x1208,self.config["output_attenuator_serial"]) #output of detectors
        self.bath_temperature_controller = None
        if self.config["bluefors_tc_ip"]:
            from submm.instruments import bluefors_tc
            self.bath_temperature_controller = bluefors_tc.temp_control(self.config["bluefors_tc_ip"],
                                                                   channel = self.config["bluefors_tc_channel"],
                                                                   heater = self.config["bluefors_tc_heater"])
        self.compressor = None
        if self.config["compressor_ip"]:
            from submm.instruments import cryomech_cpa
            self.compressor = cryomech_cpa.compressor(self.config["compressor_ip"]) # connects on each command
        self.BB_temperature_controller = None
        if self.config["cryocon_address"]:
            from submm.instruments import cryocon22C
            try:
                self.BB_temperature_controller = cryocon22C.temp_control(self.config["cryocon_address"],
                                                                         channel = self.config["cryocon_channel"],
                                                                         loop = self.config["cryocon_loop"],
                                                                         max_temp = self.config["cryocon_max_temp"] or None)
            except Exception as e: # e.g. turned off: start the readout anyway
                print("Warning: could not connect to the Cryo-con at %s (%r): BB_temperature_controller = None"
                      % (self.config["cryocon_address"], e))
        self.res_class = res_class.resonators_class([])
        self.vna_data = None
        self.tau = 4377*10**-9
        self.stream_data = None
        self.ttl_data = None
        self.average_data= None
        self.set_data_dir(self.config["data_dir"])
        self.vna_save_filename = "vna_sweep"
        self.iq_sweep_save_filename = "iq_sweep.p"
        self.stream_save_filename = "stream.p"
        self.res_class_save_filename = "resonators.csv"
        self.res_set = None
        self.power_sweep_iq_data = None
        self.power_sweep_iq_fits = None
        # self.normalizing_amplitudes is a property stored per resonator in self.res_class
        self.pbar_ascii = True

        self.folder_name = "" 
        
        if connect_rfsoc:
            (self.ctrlif, self.dataif, self.eids) = corehelpers.open(self.ctrl, self.data, opendata=self.open_data,
                                                                 verbose=self.debug, quiet=self.quiet)
            self.ctrlif.debug = [self.insane, self.show_access]

            self.lo = rfnco.rfnco("rfrtconfa",self.ctrlif,self.dataif,self.eids) # is this used anymore
            # self.lo_freq is set from the config above
            #self.lo.set_frequency(self.lo_freq,fix_phase = False)
            # the other lo for doing sweeps


            # initiate the lo
            self.regrw('0x08000018','0x6a777787') #capcel and fesel muxsel outsel use eidtest.py to view names
            self.regrw('0x08000048','0x5154')#extcel mixasel mixbsel mixasel mixbsel
            self.regrw('0x08000050','0xf25af2a5') #
            self.regrw('0x09000018','0x67777701')

            #self.lo.set_frequency(self.lo_freq) #just added does this do this command
            # equivalent of: ncoconf.py udp://10.0.15.11 .DAC=896e6 .ADC=-896e6
            self.set_rf_ncos({"DAC": self.lo_freq, "ADC": -self.lo_freq})
            # equivalent of: pktsrcsel.py udp://10.0.15.11 sproc=ENABLED
            self.set_pktsrc("sproc", "ENABLED")


            self.fset = fpgaiphelpers.makeinstance(self.ctrlif, self.eids, ":fullset:", 'fset0')
            self.tonegen = fpgaiphelpers.makeinstance(self.ctrlif, self.eids, ":tonegen:", 'fset0')
            
            self.wfplayer = fpgaiphelpers.makeinstance(self.ctrlif, self.eids, ":wfplayer:")
            #self.frontend = fpgaiphelpers.makeinstance(self.ctrlif, self.eids, ":chpfbfft:")
            self.frontend = fpgaiphelpers.makeinstance(self.ctrlif, self.eids, interfaces.channelizer)
            self.backend  = fpgaiphelpers.makeinstance(self.ctrlif, self.eids, filt = 'backend')
            #self.circb = fpgaiphelpers.makeinstance(self.ctrlif, self.eids, ":circbuffer:", "")
            #self.wfplayer.debug = self.frontend.debug = self.frontend.pfbfft.debug = self.frontend.binsel[self.group].debug \
            #    = self.frontend.fineddc[self.group].debug = self.circb.debug = (self.regaccess, self.debug, self.verbose)
            self.wfplayer.debug = self.frontend.debug = self.frontend.pfbfft.debug = self.frontend.binsel[self.group].debug \
                = self.frontend.fineddc[self.group].debug = (self.regaccess, self.debug, self.verbose)
            #assert self.wfplayer and self.frontend and self.circb
            assert self.wfplayer and self.frontend #and self.circb

            
            self.samplerate = self.wfplayer.samplerate = self.frontend.get_samplerate()
            self.iqorder = self.wfplayer.iqorder = True if self.frontend.get_iqorder() else False
            print()
            print("samplerate = %8.3f MHz   iqorder = %d" % (self.samplerate/1e6, self.iqorder))
            # per-channel output sample rate of the channelizer
            self.data_rate = self.frontend.nsets*self.samplerate/self.frontend.windowlen/self.decimate
            print("data rate = %.3f kHz" % (self.data_rate/1e3))
            print()

            (self.tonegen.samplerate, self.tonegen.iqorder) = (self.samplerate, self.iqorder)
            self.tonegen.set_i(amp = 0.5, mode = "ddstaylor-i", phase=0)
            self.tonegen.set_q(amp = 0.5, mode = "ddstaylor-q", phase=-90)
            print( self.tonegen.get_i(), self.tonegen.get_q() )
        
            # stop flow of data
            self.frontend.write_monstop(1)

            # generate and write window - accept exteneded window names
            # okay to overwirte window?
            self.window = windows.mkwinbyextname(self.window_type, self.frontend.get_windowlen(), self.frontend.get_fftlen())
            self.frontend.write_window(self.window)
            print("window =", self.window_type, len(self.window))

            #self.frontend.change_output(self.output,self.merge,self.decimate)
            self.frontend.write_fshift(self.fshift)
            self.frontend.write_pshift(self.pshift)
            self.frontend.write_qshift(self.qshift)
            print("bit shifts after filter pfbfft fineddc =", self.frontend.read_fshift(), self.frontend.read_pshift(),
                  self.frontend.read_qshift())
            print()

            # frontend output selection
            print("frontend output = %s   merge = %3d   decimate = %3d" % (self.output, self.merge, self.decimate))
            #self.frontend.change_output(self.output, self.merge, self.decimate)

            # apply tag
            if self.tag: self.frontend.write_tag(int(self.tag, 0))

            # not frontend, but anyways: program and reset circbuffer
            #self.circb.write_packetsize(self.pktsize)
            #self.circb.write_bufspace(0) # 0 => maximum supported
            #self.circb.reset()
            #print("circbuf packetsize = %5d   bufspace = %6d" % (self.circb.read_packetsize(), self.circb.read_bufspace()))

            self.set_frequencies(self.frequencies,self.amp)
            #self.set_averages(16)
            # reset every frontend block, restart flow
            self.frontend.write_rstall(1)
            self.frontend.write_rstall(0)
            self.frontend.write_monstop(0)

            # check that data is flowing: print conters 4 times
            for i in range(4):
                f = self.frontend # shorthandf
                print("running = %d   counters = %8d %8d %8d %8d" % (f.read_monrunning(), f.read_monvalcnt(), f.read_monlastcnt(),
                                                                 f.read_monpktcnt(), f.read_monlosscnt()))
            time.sleep(0.05)
            print()

            print("wfplayer freq res = %10.6f kHz" % (self.wfplayer.get_tone_freq_res() / 1000))
            print("frontend freq res = %10.6f kHz" % (self.frontend.get_chan_freq_res() / 1000))
            print()
            


    def set_rf_ncos(self, settings, verbose=True):
        '''
        Set the RF data converter NCOs, same as running ncoconf.py.
        settings: dict of {oscillator name regex: frequency in Hz}
        e.g. {"DAC": 896e6, "ADC": -896e6} is equivalent to
        ncoconf.py udp://10.0.15.11 .DAC=896e6 .ADC=-896e6
        '''
        osclist = []
        rfeids = fpgaiphelpers.filtereid(self.eids, ":rfrtconf:", index=None)
        for i in range(len(rfeids)):
            rtconf = fpgaiphelpers.makeinstance(self.ctrlif, self.eids, ":rfrtconf:", index=i)
            for osc in rtconf.lo:
                if osc is None:
                    continue
                osclist.append((rtconf.entityid.path, osc.name, osc))

        for argname, freq in settings.items():
            matched = False
            for path, name, osc in osclist:
                if not re.search(argname, name):
                    continue
                matched = True
                ref = osc.get_ref_freq()
                requested = float(freq)
                while ref / 2 <= requested: requested -= ref
                while requested < -ref / 2: requested += ref
                actual = osc.set_freq(requested)
                while ref / 2 < actual: actual -= ref
                if verbose:
                    print("NCO %s.%s: %.9f Hz -> %.9f Hz (error %.6f mHz)"
                          % (path, name, float(freq), actual, (requested - actual) * 1e3))
            if not matched:
                print("Warning: no RF NCO matching '%s' found" % argname)

    def set_pktsrc(self, objname, choice, srcname=None, verbose=True):
        '''
        Select packet sources, same as running pktsrcsel.py.
        objname: regex matched against the packet source object name (e.g. "sproc")
        choice: source selection to write (e.g. "ENABLED")
        srcname: optional regex matched against the source name
        e.g. set_pktsrc("sproc", "ENABLED") is equivalent to
        pktsrcsel.py udp://10.0.15.11 sproc=ENABLED
        '''
        pkteids = fpgaiphelpers.filtereid(self.eids, interfaces.pktsrc, self.ctrlif.url.fragment, None)
        for eid in pkteids:
            classobj = fpgaiphelpers.findclass(eid.vlnv)
            classobj(self.ctrlif, offset=eid.base, entityid=eid) # instantiate, registers the pktsrc

        matched = False
        for obj, sname in interfaces.pktsrc.get_pktsrc_list():
            if objname and not re.search(objname, obj.get_pktsrc_name()): continue
            if srcname and not re.search(srcname, sname): continue
            matched = True
            obj.write_pktsrc(choice, srcname=sname)
            if verbose:
                print("pktsrc %s.%s -> %s" % (obj.get_pktsrc_name(), sname, obj.read_pktsrc(sname)))
        if not matched:
            print("Warning: no packet source matching '%s' found" % objname)

    def regrw(self,addr,data=None):
        match = re.fullmatch("([^=\s]+)", addr)
        assert match
        
        def report(op):
            print("0x%08x %02s 0x%08x %10u" % (iaddr, op, idata, idata))
            
        if data == None:
            iaddr = int(addr, 0)
            idata = self.ctrlif.read_uint(iaddr)
            report(" =")

        else:
            iaddr = int(addr, 0)
            idata = int(data, 0)
            report(":=")
            self.ctrlif.write_uint(iaddr, idata)
            
    def set_averages(self,average):
        self.downsample = average
        # use powers of 2
        #all registers in spreamproc
        self.regrw('0x08e0002c','2') #presel
        self.regrw('0x08e00024','0') #ibs
        self.regrw('0x08e00028','0') #obs
        self.regrw('0x08e00030','0') #pca start of averaging index 0 start counting
        self.regrw('0x08e00034','1') #pcb start of adding
        self.regrw('0x08e00038',str(average-2)) #pcc n-1 averageing
        self.regrw('0x08e0003c',str(average-1)) #pcd average number
        self.regrw('0x08e00040','0x00150014') # sela
        self.regrw('0x08e00044','0x07150614') # selb
        self.regrw('0x08e00048','0x07150614') # selc
        self.regrw('0x08e0004c','0x37150614') # seld
        self.regrw('0x08e00068','0x'+f'{self.merge:04x}'+'0001') # pktdec, pktmerge
        #self.regrw('0x03e00068','0x00010001') #find to always set merge to 1?
        self.regrw('0x08e00058','0x0000000') # postshift used to divide i.e to average instead of sum 0xfcfc0000
            
    def bytes_to_read(self, duration):
        '''
        Number of bytes to request from dataif.readall() to capture `duration` seconds of data.
        Over UDP readall counts every packet as 8192 bytes, so this is really a packet count * 8192.
        Packets that arrive:
          raw stream (only when merge > 1, frontend output is 'None' otherwise): data_rate/merge per second
          averaged sproc stream (pktmerge = merge): data_rate/downsample/merge per second
        '''
        packets_per_second = self.data_rate/self.downsample/self.merge # sproc averaged packets
        if self.merge > 1:
            packets_per_second += self.data_rate/self.merge # raw stream packets
        n_packets = max(1, int(duration*packets_per_second))
        return n_packets*1024*8

    def set_data_dir(self, data_dir):
        '''
        Change where data is saved, creating the directory if needed
        {date} in data_dir is replaced with today's date, e.g. "~/multitone_data/{date}" -> "~/multitone_data/20261211"
        '''
        self.data_dir = os.path.expanduser(data_dir.replace("{date}", time.strftime("%Y%m%d")))
        print("data_dir = " + self.data_dir)
        if not os.path.exists(self.data_dir):
            os.makedirs(self.data_dir)

    def create_folder(self, folder_name = ""): # Added by AnV
        self.folder_name = folder_name; 
        if not os.path.exists(self.data_dir + self.folder_name):
            os.mkdir(self.data_dir + folder_name);
            print("Measured data will be saved to a new folder: " + folder_name);
        else:
            print("Measured data will be saved to an existing folder: " + folder_name);
            
            
    def variables(self):
        print("readout object's variables")
        for key in self.__dict__.keys():
            if isinstance(self.__dict__[key],np.ndarray):
                print(key,"numpy array with shape ",self.__dict__[key].shape)
            elif isinstance(self.__dict__[key],list):
                print(key,"list of length",len(self.__dict__[key]))
            elif key == 'res_class':
                print(key,"Resonator class with len ",len(self.__dict__[key].resonators))
            else:
                print(key,self.__dict__[key])

    def set_frequencies(self,frequencies,amplitude,random_phase = True,fill_DAQ_range = True):
        '''
        set frequencies
        a lot of this should probably be migrated into the wfplayer class
        '''
        try:
            len(frequencies)
        except:
            frequencies = [frequencies]
        self.frequencies = frequencies
        if np.isscalar(amplitude): # supplying array or of amplitudes?
            amplitude = np.ones(len(frequencies))*amplitude
        if random_phase:
            np.random.seed()
            phase = np.random.uniform(0., 360, len(frequencies))
        else:
            phase = np.zeros(len(frequencies))

        self.phase = phase

        n_tones = len(frequencies)
        #if self.mode == 'ttl': # packets are twice as big not true anymore
        #    self.merge = 501//n_tones #how many samples in a packet
        #else:
        self.merge = 1001//n_tones #how many samples in a packet   
        print("merge = "+str(self.merge))

        #if self.mode == 'ttl':
            #self.frontend.change_output('None')# this correct?
            #self.backend.change_output('INPUT',self.merge,self.decimate) # maybe
        #else:
        if self.merge == 1: #this happens if more than 500 tones run out of bandwidth for full speed stream
            self.frontend.change_output('None', self.merge, self.decimate)
        else:
            self.frontend.change_output(self.output, self.merge, self.decimate)
        self.backend.change_output('None')
        self.set_averages(self.downsample)

        self.real_freq_list = []
        self.wfplayer.del_tone(groupid = self.group)
        for i in range(0,len(frequencies)):
            self.wfplayer.set_tone(self.group,i,frequencies[i],phase[i],phase[i],amplitude[i],amplitude[i])
            self.real_freq_list.append(self.wfplayer.get_tone(self.group,i)[0])

        if fill_DAQ_range:
            # build the waveform without writing it, rescale the amplitudes, then write only once
            self.generate_waveform()
            maximum_of_wave = np.max((np.abs(np.real(self.wfplayer.wave)),np.abs(np.imag(self.wfplayer.wave))))
            scale_factor = (0.9*(2**16//2-1))/maximum_of_wave
            amplitude = amplitude*scale_factor
            self.amplitude = amplitude
            self.real_freq_list = []
            self.wfplayer.del_tone(groupid = self.group)
            for i in range(0,len(frequencies)):
                self.wfplayer.set_tone(self.group,i,frequencies[i],phase[i],phase[i],amplitude[i],amplitude[i])
                self.real_freq_list.append(self.wfplayer.get_tone(self.group,i)[0])
            self.write_tone_list()
            maximum_of_wave = np.max((np.abs(np.real(self.wfplayer.wave)),np.abs(np.imag(self.wfplayer.wave))))
            if maximum_of_wave>0.95*(2**16//2-1):
                print("!!!!Warning you may be clipping DAC waverform!!!!")
        else:
            self.write_tone_list()

        # old way with list
        #self.real_freq_list = self.wfplayer.set_tone_list(self.group, frequencies, write=True, amp=amplitude[0])
        self.chanlist = self.frontend.set_chan_list(self.group, self.real_freq_list, write=True)
        self.binnolist = [ self.frontend.get_chan(self.group, i)[1] for i in self.chanlist ]

        print()
        print("     asked         actual       fftbin  channel")
        for i in range(len(frequencies)):
            print("  %8.3f MHz   %8.3f MHz   %6d   %6d" % (frequencies[i]/1e6, self.real_freq_list[i]/1e6,
                                                           self.binnolist[i], self.chanlist[i]))

        print()

    def generate_waveform(self):
        '''
        Fast replacement for the waveform generation in wfplayer.write_tone_list().
        Every tone sits on an integer bin n of the waveform buffer (length depth), so the sum of
        all tones is just an inverse FFT of the tone spectrum instead of one full-length
        complex exponential per tone. Result is stored in self.wfplayer.wave, same as the library.
        '''
        wf = self.wfplayer
        depth = wf.depth
        params = [p for g in range(wf.get_group_count()) for p in wf.tonelist[g].values()]
        params = np.array([p for p in params if p[0] != 0], dtype=float).reshape(-1, 5) # library refuses to add DC
        bins = params[:, 0].astype(np.int64) % depth
        spec_i = np.zeros(depth, dtype=complex)
        spec_q = np.zeros(depth, dtype=complex)
        np.add.at(spec_i, bins, params[:, 3]*32767.0*np.exp(2j*np.pi*params[:, 1]/360.0))
        np.add.at(spec_q, bins, params[:, 4]*32767.0*np.exp(2j*np.pi*params[:, 2]/360.0))
        wave_i = np.fft.ifft(spec_i)*depth
        if np.array_equal(spec_i, spec_q):
            wave_q = wave_i
        else:
            wave_q = np.fft.ifft(spec_q)*depth
        wf.wave = wave_i.real + 1j*wave_q.imag
        return wf.wave

    def waveform_to_values(self, wave):
        '''
        Vectorized version of the per-sample clip/truncate/pack loop in wfplayer.write_tone_list()
        '''
        def to_uint16(x):
            return np.trunc(np.clip(x, -32768, 32767)).astype(np.int64) & 0xFFFF
        real, imag = to_uint16(wave.real), to_uint16(wave.imag)
        values = (real << 16 | imag) if self.wfplayer.iqorder else (imag << 16 | real)
        return values.tolist()

    def write_tone_list(self):
        '''
        Same result as self.wfplayer.write_tone_list() but much faster
        '''
        self.wfplayer.write_values(self.waveform_to_values(self.generate_waveform()))

    def write_scaled_frequencies(self,scale):
        amplitude = self.amplitude*scale
        self.real_freq_list = []
        self.wfplayer.del_tone(groupid = self.group)
        for i in range(0,len(self.frequencies)):
            self.wfplayer.set_tone(self.group,i,self.frequencies[i],self.phase[i],self.phase[i],amplitude[i],amplitude[i])
            self.real_freq_list.append(self.wfplayer.get_tone(self.group,i)[0])
        self.write_tone_list()
        maximum_of_wave = np.max((np.abs(np.real(self.wfplayer.wave)),np.abs(np.imag(self.wfplayer.wave))))
        print("max of wave = ",maximum_of_wave)

        self.chanlist = self.frontend.set_chan_list(self.group, self.real_freq_list, write=True)
        self.binnolist = [ self.frontend.get_chan(self.group, i)[1] for i in self.chanlist ]
            
    def iq_sweep(self,span = 100*10**3,npts = 101,average_time = 0.1,offset = 0.0,plot = True,leave = True,fit = False):
        if self.iq_sweep_data is not None:
            self.iq_sweep_data_old = self.iq_sweep_data
            self.iq_sweep_freqs_old = self.iq_sweep_freqs
        to_read = self.bytes_to_read(average_time)
        #self.iq_sweep_freqs_lo = np.linspace(self.lo_freq-span/2+offset,self.lo_freq+span/2+offset,npts)
        self.iq_sweep_freqs_lo = np.linspace(-span/2+offset,span/2+offset,npts)
        self.iq_sweep_freqs = np.zeros((npts,len(self.real_freq_list)))
        #for m in range(0,len(self.real_freq_list)):
        #    self.iq_sweep_freqs[:,m] = self.iq_sweep_freqs_lo+self.real_freq_list[m]
        self.iq_sweep_data = np.zeros((len(self.iq_sweep_freqs),len(self.real_freq_list)),dtype ='complex')
        self.fset.write_mixmode(0xf25af2a5)

        actual_iq_sweep_freqs = np.asarray(())
        
        for n, nominalf in tqdm(enumerate(self.iq_sweep_freqs_lo),total = npts,leave = leave,ascii = self.pbar_ascii):
            self.tonegen.set_i(freq = nominalf); self.tonegen.set_q(freq = nominalf);
            time.sleep(0.01)
            curr_freq = self.tonegen.get_i()[0]#self.lo.get_frequency()                                                                                         
            actual_iq_sweep_freqs = np.append(actual_iq_sweep_freqs,curr_freq)
            #self.lo.set_frequency(freq,verbose = True)
            #time.sleep(0.1)
            #self.lo.get_frequency()
            alldata_array = self.get_data(to_read,verbose = False)
            for m in range(0,alldata_array.shape[1]):
                self.iq_sweep_data[n,m] = np.mean(alldata_array[:,m])   
                #self.iq_sweep_data[n,m] = np.mean(signal.decimate(alldata_array[:,m],10))


        for m in range(0,len(self.real_freq_list)):                                                                                                             
            self.iq_sweep_freqs[:,m] = self.lo_freq + actual_iq_sweep_freqs+self.real_freq_list[m]  

        if self.tau is not None:
            self.iq_sweep_data_corr = np.zeros(self.iq_sweep_data.shape,dtype = 'complex')
            for m in range(0,self.iq_sweep_data.shape[1]):
                self.iq_sweep_data_corr[:,m] = cal.remove_cable_delay(self.iq_sweep_freqs[:,m],self.iq_sweep_data[:,m],self.tau)
        #self.lo.set_frequency(self.lo_freq)
        #self.fset.write_mixmode(0x00010001)
        self.tonegen.set_i(freq = 0); self.tonegen.set_q(freq = 0);
        time.sleep(0.1)
        if fit:
            self.fit_iq_sweep()
        elif plot:
            self.plot_iq_sweep()

    def plot_iq_sweep(self,plot_two = False,retune = False):
        if self.iq_sweep_data is not None:
            if not plot_two:
                if self.iq_sweep_data_corr is not None:
                    ip = tune_resonators.InteractivePlot(self.iq_sweep_freqs,self.iq_sweep_data_corr,retune = retune,
                                                  combined_data = self.iq_sweep_freqs[self.iq_sweep_freqs.shape[0]//2,:]/10**6,
                                                      combined_data_names = ["Resonator Frequencies (MHz)"],
                                                     flags = self.current_flags())
                else:
                    ip = tune_resonators.InteractivePlot(self.iq_sweep_freqs,self.iq_sweep_data,retune = retune,
                                                  combined_data = self.iq_sweep_freqs[self.iq_sweep_freqs.shape[0]//2,:]/10**6,
                                                      combined_data_names = ["Resonator Frequencies (MHz)"],
                                                     flags = self.current_flags())
                self.update_flags(ip.flags)
            else:
                if self.iq_sweep_data_old is not None:
                    multi_sweep_freqs = np.dstack((np.expand_dims(self.iq_sweep_freqs,axis = 2),np.expand_dims(self.iq_sweep_freqs_old,axis = 2)))
                    multi_sweep_z = np.dstack((np.expand_dims(self.iq_sweep_data,axis = 2),np.expand_dims(self.iq_sweep_data_old,axis = 2)))
                    ip = tune_resonators.InteractivePlot(multi_sweep_freqs,multi_sweep_z,retune = retune,
                                                  combined_data = self.iq_sweep_freqs[self.iq_sweep_freqs.shape[0]//2,:]/10**6,
                                                         combined_data_names = ["Resonator Frequencies (MHz)"],
                                                         flags = self.current_flags())
                    if ip.flags is not None:
                        self.update_flags(ip.flags)
                else:
                    print("only one iq sweep data set found cannot plot two")
        else:
            print("No IQ sweep data found: unable to plot")

    def plot_tone_powers(self, retune = False):
        '''
        Like plot_iq_sweep, but the combined data panel shows the tone power of each resonator
        from the normalizing amplitudes, in dB relative to the median tone (20*log10(amp/median(amp))),
        plus the resonator frequencies.
        '''
        if self.iq_sweep_data is None:
            print("No IQ sweep data found: unable to plot")
            return
        amplitudes = self.normalizing_amplitudes
        if amplitudes is None:
            print("No normalizing amplitudes found: run power tuning first")
            return
        if len(amplitudes) != self.iq_sweep_data.shape[1]:
            print("number of normalizing amplitudes (%d) does not match the number of resonators in the iq sweep (%d)"
                  % (len(amplitudes), self.iq_sweep_data.shape[1]))
            return
        tone_power_db = 20*np.log10(amplitudes/np.median(amplitudes))
        frequencies_mhz = self.iq_sweep_freqs[self.iq_sweep_freqs.shape[0]//2,:]/10**6
        z = self.iq_sweep_data_corr if self.iq_sweep_data_corr is not None else self.iq_sweep_data
        ip = tune_resonators.InteractivePlot(self.iq_sweep_freqs, z, retune = retune,
                                             combined_data = np.column_stack((tone_power_db, frequencies_mhz)),
                                             combined_data_names = ["Tone power (dB)", "Resonator Frequencies (MHz)"],
                                             combined_data_format = ["Tone power: {:.2f} dB", "Frequency: {:.3f} MHz"],
                                             flags = self.current_flags())
        self.update_flags(ip.flags)

    def retune_resonators(self,find_min = False,write_resonator_tones = True,interactive = True):
        '''
        Move the tones to the resonances in the last iq sweep: the max of dI/dQ (or the minimum with find_min).
        interactive: check/override them in the tuning window (blocks until it is closed); False picks them
        automatically.
        '''
        if self.res_class.len_use_true() != self.iq_sweep_data.shape[1]:
            print("number of resonators in iq data does not match number of currently"+\
                  "active resonator cannot retune because iq information is ambiguous")
            return
        # could allow this if I do some matching to figure out what is what
        #    confirmation = input("number of resonators in iq data does not match"+\
        #                         "number of currently active resonators: Proceed? y/n")
        #    if confirmation in yeses: #should I allow this
        #        pass 
        #    else:
        #        return
        if self.iq_sweep_data_corr is not None:
            new_frequencies = tune_resonators.tune_kids(self.iq_sweep_freqs,self.iq_sweep_data_corr,find_min = find_min,
                                                        interactive = interactive)
        else:
            new_frequencies = tune_resonators.tune_kids(self.iq_sweep_freqs,self.iq_sweep_data,find_min = find_min,
                                                        interactive = interactive)
        if self.res_class.len_use_true() == self.iq_sweep_data.shape[1]:
            # change freqeuncies in resonator class
            new_frequencies_index = 0
            for resonator in self.res_class.resonators:
                if resonator.use:
                    resonator.frequency = new_frequencies[new_frequencies_index]
                    new_frequencies_index += 1
        if write_resonator_tones:
            self.write_resonator_tones()


    def vna_sweep(self,start = None,stop = None,resolution = 1*10**3,average_time = 0.01,n_tones = 1001, plot=True, set_freqs=True):
        '''
        Pretend we are vna for finding resonances
        start, stop: sweep range in Hz, default LO - 450 MHz to LO + 450 MHz
                     start is never allowed below 100 MHz
        n_tones: number of tones spread evenly from start to stop (max 1001),
                 each tone sweeps +/- half the tone spacing
        '''
        min_start = 100*10**6
        if start is None:
            start = self.lo_freq - 450*10**6
        if stop is None:
            stop = self.lo_freq + 450*10**6
        if start < min_start:
            print("start limited to %.1f MHz (was %.1f MHz)" % (min_start/1e6, start/1e6))
            start = min_start
        max_tones = 1001
        if n_tones > max_tones:
            print("n_tones limited to %d (was %d)" % (max_tones, n_tones))
            n_tones = max_tones
        n_tones = max(1, int(n_tones))

        # The wfplayer can only put tones on a grid of tone_res, so make the tone spacing an
        # (even) multiple of tone_res and put the tones on that grid. Otherwise each tone gets
        # rounded independently and the spacing between tones is not uniform.
        # Spacing is rounded up so n_tones still cover start to stop.
        tone_res = self.wfplayer.get_tone_freq_res()
        tone_spacing = (stop-start)/max(1, n_tones-1)
        tone_spacing = np.ceil(tone_spacing/(2*tone_res))*2*tone_res
        first_tone = np.round((start-self.lo_freq)/tone_res)*tone_res
        frequencies = first_tone + np.arange(n_tones)*tone_spacing
        if np.any(np.abs(frequencies) < tone_res/2): #don't put tone on LO, shift grid by half a spacing
            frequencies = frequencies + tone_spacing/2
        self.frequencies = list(frequencies)
        print("Using %d tones for VNA sweep, tone spacing = %.3f kHz" % (n_tones, tone_spacing/1e3))

        # each tone sweeps [-spacing/2, spacing/2) in equal steps so neighboring tones' sweeps
        # butt up against each other with the same step and no duplicated frequency
        npts = max(1, int(round(tone_spacing/resolution)))
        iq_sweep_freqs = -tone_spacing/2 + np.arange(npts)*tone_spacing/npts
        if set_freqs:
            self.set_frequencies(self.frequencies,amplitude = 0.8/n_tones)

        self.vna_freqs = np.asarray(())
        #for m in range(0,len(self.real_freq_list)):
        #    self.vna_freqs = np.append(self.vna_freqs,self.real_freq_list[m]+iq_sweep_freqs)

        # 1 packet is 8k = 1024*8 each pa
        to_read = self.bytes_to_read(average_time)
        # at some point should turn this into an integration time
        print(to_read)
        iq_sweep_data = np.zeros((len(iq_sweep_freqs),len(self.real_freq_list)),dtype ='complex')

        pbar = tqdm(enumerate(iq_sweep_freqs),total = len(iq_sweep_freqs),ascii=self.pbar_ascii)

        self.fset.write_mixmode(0xf25af2a5)

        actual_iq_sweep_freqs = np.asarray(())
        for n, nominalf in pbar:
            #self.lo.set_frequency(freq)
            #print(nominalf)
            self.tonegen.set_i(freq = nominalf); self.tonegen.set_q(freq = nominalf);
            time.sleep(0.001)
            curr_freq = self.tonegen.get_i()[0]#self.lo.get_frequency()
            actual_iq_sweep_freqs = np.append(actual_iq_sweep_freqs,curr_freq)
            pbar.set_description(f'{"%3.3f" % (curr_freq/10**6)} MHz')
            #print(str(curr_freq/10**6)+" MHz")
            alldata_array = self.get_data(to_read,verbose = False)
            for m in range(0,alldata_array.shape[1]):
                iq_sweep_data[n,m] = np.mean(alldata_array[:,m])

        #self.fset.write_mixmode(0x00010001)
                
        for m in range(0,len(self.real_freq_list)):                                                                                                            
            self.vna_freqs = np.append(self.vna_freqs,self.lo_freq+self.real_freq_list[m]+actual_iq_sweep_freqs)
        

        self.vna_data = np.asarray(())
        for m in range(0,len(self.real_freq_list)):
            self.vna_data = np.append(self.vna_data,iq_sweep_data[:,m])

        if plot:
            self.plot_vna_sweep()


    def get_stream_data(self,stream_time= 60):
        #self.lo.set_frequency(self.lo_freq) #make sure LO is back at nominal frequency
        time.sleep(0.1)
        stream_len = self.bytes_to_read(stream_time)
        self.stream_frequencies = [freq + self.lo_freq for freq in self.real_freq_list]
        if self.mode == 'ttl':
            self.stream_data, self.ttl_data  = self.get_data(stream_len,verbose = False,ttl = True,average = self.average)
        elif self.average:
            self.stream_data, self.average_data = self.get_data(stream_len,verbose = False,average = self.average)
        else:
            self.stream_data = self.get_data(stream_len,verbose = False)


    def plot_iq_and_stream(self):
        '''
        Plot the iq sweep with the averaged (FPGA downsampled) stream data on top, both corrected for the
        cable delay self.tau. In ttl mode self.stream_data is the averaged data, otherwise self.average_data.
        '''
        average_data = self.stream_data if self.mode == 'ttl' else self.average_data
        if average_data is None:
            print("No averaged stream data found: unable to plot")
            return
        if self.iq_sweep_data is None:
            print("No IQ sweep data found: unable to plot")
            return
        if self.tau is not None:
            # same as self.iq_sweep_data_corr, but also right for iq sweep data loaded from a file
            iq_sweep_data = cal.remove_cable_delay(self.iq_sweep_freqs,self.iq_sweep_data,self.tau)
            stream_freqs = np.asarray(self.stream_frequencies)
            average_data = cal.remove_cable_delay(stream_freqs[np.newaxis,:],average_data,self.tau)
        else:
            iq_sweep_data = self.iq_sweep_data
        ip = tune_resonators.InteractivePlot(self.iq_sweep_freqs,iq_sweep_data,
                                              stream_data = average_data,
                                              retune = False,flags = self.current_flags())
        self.update_flags(ip.flags)


    def plot_vna_sweep(self):
        plt.figure(1)
        plt.plot(self.vna_freqs/10**6,20*np.log10(np.abs(self.vna_data)))
        plt.xlabel("Frequency (MHz)")
        plt.ylabel("Power (dB)")
        plt.title("VNA Sweep")
        plt.show()

    def save_vna_data(self,save_as_pickle = False):
        timestr = time.strftime("%Y%m%d_%H%M%S")
        save_filename = self.data_dir+"/"+timestr+"_"+self.vna_save_filename
        data_io.write_vna_data(save_filename,self.vna_freqs,self.vna_data,save_as_pickle = save_as_pickle)

    def load_vna_data(self,filename = None):
        if not filename: # look for most recent file
            list_of_files = glob.glob(self.data_dir+'/*'+self.vna_save_filename+'*')
            latest_file = max(list_of_files, key=os.path.getctime)
            self.vna_freqs,self.vna_data = data_io.read_vna_data(latest_file)
        else:
            try:
                self.vna_freqs,self.vna_data = data_io.read_vna_data(filename)
            except:
                print("could not read file: "+filename)
                if not os.path.exists(filename):
                    print(filename+" does not seem to exist")
                else:
                    print("error with file "+filename)

    def save_iq_data(self,filename_suffix = ""):
        timestr = time.strftime("%Y%m%d_%H%M%S") 
        save_filename = self.data_dir + "/" + self.folder_name + "/" +timestr+"_"+self.iq_sweep_save_filename.split(".")[0]+\
            filename_suffix+"."+self.iq_sweep_save_filename.split(".")[1] # Anna
        data_io.write_iq_sweep_data(save_filename,self.iq_sweep_freqs,self.iq_sweep_data)
        return save_filename

    def load_iq_data(self,filename = None):
        if not filename:
            list_of_files = glob.glob(self.data_dir+'/*'+self.iq_sweep_save_filename)
            latest_file = max(list_of_files, key=os.path.getctime)
            self.iq_sweep_freqs,self.iq_sweep_data = data_io.read_iq_sweep_data(latest_file)
        else:
            try:
                if self.iq_sweep_data is not None:
                    self.iq_sweep_data_old = self.iq_sweep_data
                    self.iq_sweep_freqs_old = self.iq_sweep_freqs
                self.iq_sweep_freqs,self.iq_sweep_data = data_io.read_iq_sweep_data(filename)
            except:
                print("could not read file: "+filename)
                if not os.path.exists(filename):
                    print(filename+" does not seem to exist")
                else:
                    print("error with file "+filename)

    def save_stream_data(self,filename_suffix = "", folder_name = "Test", downsampling = 1):
        # Added a new downsampling parameter downsampling  = 250 (default -> 1 kHz sampling rate), by AnV 01/19/2024 
        timestr = time.strftime("%Y%m%d_%H%M%S");
        save_filename = self.data_dir + "/" + self.folder_name + "/" + timestr+"_"+self.stream_save_filename.split(".")[0]+\
            filename_suffix+"."+self.stream_save_filename.split(".")[1]
        #stream_data_downsampled = signal.resample_poly(self.stream_data, 1, downsampling, padtype = 'mean'); 
        if self.average:
            stream_data_downsampled = self.average_data
        else:
            stream_data_downsampled = self.stream_data
        if self.mode == 'ttl':
            #ttl_data_downsampled = np.round(signal.resample_poly(self.ttl_data.astype('float'), 1, downsampling, padtype = 'constant'));
            #data_io.write_stream_data(save_filename,self.stream_frequencies,stream_data_downsampled,ttl_data = ttl_data_downsampled, downsampling = downsampling);
            data_io.write_stream_data(save_filename,self.stream_frequencies,self.stream_data,ttl_data = self.ttl_data, downsampling = downsampling);
            # Downsampling also added to data_io.write ... function by AnV on 01/19/2024
        else:
            data_io.write_stream_data(save_filename,self.stream_frequencies,stream_data_downsampled, downsampling = self.downsample);
        return save_filename

    def load_stream_data(self,filename = None):
        if not filename:
            list_of_files = glob.glob(self.data_dir+'/*'+self.stream_save_filename)
            latest_file = max(list_of_files, key=os.path.getctime)
            self.stream_freqs,self.stream_data = data_io.read_stream_data(latest_file)
        else:
            try:
                if self.mode == 'ttl':
                    self.stream_frequencies,self.stream_data,self.ttl_data = data_io.read_stream_data(filename)
                else:
                    self.stream_frequencies,self.stream_data = data_io.read_stream_data(filename)
            except:
                print("could not read file: "+filename)
                if not os.path.exists(filename):
                    print(filename+" does not seem to exist")
                else:
                    print("error with file "+filename)
                    
    def find_resonators(self):
        if list(self.vna_data): #pythonic booleaness of list/None does not work on np.arrays() 
            if len(self.res_class.resonators)==0: #first time finding resonators
                ip = find_res.find_vna_sweep(self.vna_freqs,self.vna_data)
                for m in range(len(ip.kid_idx)):
                    self.res_class.resonators.append(res_class.resonator(ip.chan_freqs[ip.kid_idx[m]],
                                                                         use = True))
                    self.res_class.resonators[m].flags = ip.flags[m]
            else:
                print("Code to handle retunning from vna")
                self.res_class = resonator_class.resonators_class([]);
                ip = find_res.find_vna_sweep(self.vna_freqs,self.vna_data)
                for m in range(len(ip.kid_idx)):
                    self.res_class.resonators.append(res_class.resonator(ip.chan_freqs[ip.kid_idx[m]],
                                                                         use = True))
                    self.res_class.resonators[m].flags = ip.flags[m]
                        
        else:
            print("No VNA data found")

    def save_res_class(self):
        timestr = time.strftime("%Y%m%d_%H%M%S")
        save_filename = self.data_dir+"/"+timestr+"_"+self.res_class_save_filename
        data_io.write_resonators_class(save_filename,self.res_class)

    def load_res_class(self,filename = None):
        if not filename:
            list_of_files = glob.glob(self.data_dir+'/*'+self.res_class_save_filename)
            print(list_of_files) # AnV
            latest_file = max(list_of_files, key=os.path.getctime)
            self.res_class = data_io.read_resonators_class(latest_file)
        else:
            try:
                self.res_class = data_io.read_resonators_class(filename)
            except:
                print("could not read file: "+filename)
                if not os.path.exists(filename):
                    print(filename+" does not seem to exist")
                else:
                    print("error with file "+filename)
        
            

    def get_data(self,to_read,verbose= True,ttl = False,average = False): 
        self.dataif.reset()
        (nbytes,raw_data) = self.dataif.readall(to_read)
        #print(nbytes)
        if verbose:
            print("raw data",sys.getsizeof(raw_data))
        #(headeroffsets, payloadoffsets, payloadlengths, seqnos) = \
            #packetparser.findlongestcontinuous(raw_data, incr=512)

        if self.merge > 1:
            (headeroffsets, payloadoffsets, payloadlengths, seqnos) = \
                packetparser.findlongestcontinuous(raw_data, incr=512, srcid = 142999584) # Added by AnV 02/01/2024

        
            if verbose:
                print(sys.getsizeof(headeroffsets),sys.getsizeof(payloadoffsets),sys.getsizeof(payloadlengths),sys.getsizeof(seqnos))
            (consumed, alldata) = packetparser.parsemany(raw_data, headeroffsets[0], payloadoffsets, verbose = verbose)
            if verbose:
                print(sys.getsizeof(consumed),sys.getsizeof(alldata))

            alldata_array = np.zeros(alldata.data.shape,dtype = 'complex')
            alldata_array = alldata.data['i']+1j*alldata.data['q']
        else:
            average = True
        if average:
            (headeroffsets, payloadoffsets, payloadlengths, seqnos) = \
                                packetparser.findlongestcontinuous(raw_data, incr=512, srcid = 149422176) #
            (average_consumed, average_alldata) = packetparser.parsemany(raw_data, headeroffsets[0], payloadoffsets, verbose = verbose)
            if verbose:
                print("the shape of average_alldata is ",average_alldata.shape)
            average_alldata_array = np.zeros(average_alldata.data.shape,dtype = 'complex')
            # the FPGA (sproc) sums self.downsample samples: divide to make it an average in the same units as the full rate data
            average_alldata_array = (average_alldata.data['i']+1j*average_alldata.data['q'])/self.downsample
            if self.mode != 'ttl':
                if self.merge >1:
                    return alldata_array, average_alldata_array
                else:
                    return average_alldata_array
        if ttl:
            
            (headeroffsets, payloadoffsets, payloadlengths, seqnos) = \
                packetparser.findlongestcontinuous(raw_data, incr=512, srcid = 101187616) # Added by AnV 02/01/2024
            
            if verbose:
                print(sys.getsizeof(headeroffsets),sys.getsizeof(payloadoffsets),sys.getsizeof(payloadlengths),sys.getsizeof(seqnos))
            (ttlconsumed, ttldata) = packetparser.parsemany(raw_data, headeroffsets[0], payloadoffsets, verbose = verbose)
            
            ttl_value_list = [];
            ttl_time_list = []; 
            for i in range(0, ttldata.data.shape[0]):
                #if ttldata.data[i]['active'] == 2147483648 or ttldata.data[i]['active'] == 3221225472: # Do not use
                ttl_value_list.append(float(bin(ttldata.data[i]['value'][0])[-1]))
                if average:
                    ttl_time_list.append(float(ttldata.data[i]['t'][0])*10000/2560*pow(10,-9)-average_alldata.timestamp)
                else:
                    ttl_time_list.append(float(ttldata.data[i]['t'][0])*10000/2560*pow(10,-9)-alldata.timestamp)
                       
            if verbose:
                print(sys.getsizeof(consumed),sys.getsizeof(alldata)) 


            ttl_value = np.asarray(ttl_value_list)
            readout.ttl_value = ttl_value
            ttl_time = np.asarray(ttl_time_list)
            ttl_time = ttl_time
            readout.ttl_time = ttl_time

            ttl_interp = interpolate.interp1d(ttl_time, ttl_value, kind='previous',bounds_error = False,fill_value = "extrapolate");
            #ttl_array = ttl_interp(np.linspace(ttl_time[0], ttl_time[-1], len(alldata_array.data)));
            if average:
                print("here")# from 0 to total time length spaceing 
                ttl_array = ttl_interp(np.linspace(0,average_alldata.data.shape[0]/self.data_rate*self.downsample,average_alldata.data.shape[0]))
            else:
                ttl_array = ttl_interp(np.linspace(0,alldata.data.shape[0]/self.data_rate,alldata.data.shape[0]))
                
            # Testing 
            #self.alldata_array = alldata_array
            #self.ttl_array = ttl_array
            if average:
                return average_alldata_array, ttl_array
            else:
                return alldata_array, ttl_array
        if verbose:
            print(sys.getsizeof(alldata_array))
        return alldata_array


    def close(self):
        for attenuator in (self.input_attenuator, self.output_attenuator):
            if attenuator is not None and hasattr(attenuator, "close"):
                attenuator.close()
        if self.BB_temperature_controller is not None:
            self.BB_temperature_controller.close()
        self.dataif.close()
        self.ctrlif.close()

    def get_ADC_wave(self):
        # frontend output selection                                                                                             
        #print("frontend output = %s   merge = %3d   decimate = %3d" % (self.output, self.merge, self.decimate))
        self.frontend.write_monstop(1)
        self.frontend.change_output("INPUT", 1, 8193)
        # not frontend, but anyways: program and reset circbuffer                                                               
        self.circb.write_packetsize(self.pktsize)
        self.circb.write_bufspace(0) # 0 => maximum supported                                                                   
        self.circb.reset()
        print("circbuf packetsize = %5d   bufspace = %6d" % (self.circb.read_packetsize(), self.circb.read_bufspace()))
        # reset every frontend block, restart flow                                                                              
        self.frontend.write_rstall(1)
        self.frontend.write_rstall(0)
        self.frontend.write_monstop(0)

        time.sleep(1)
        self.adc_wave = self.get_data(32*1024)
        self.adc_wave = self.adc_wave[0,:]
        # change back to normal operation
        self.frontend.write_monstop(1)
        self.frontend.change_output(self.output, self.merge, self.decimate)
        # not frontend, but anyways: program and reset circbuffer
        self.circb.write_packetsize(self.pktsize)
        self.circb.write_bufspace(0) # 0 => maximum supported                                                                   
        self.circb.reset()
        print("circbuf packetsize = %5d   bufspace = %6d" % (self.circb.read_packetsize(), self.circb.read_bufspace()))
        # reset every frontend block, restart flow
        self.frontend.write_rstall(1)
        self.frontend.write_rstall(0)
        self.frontend.write_monstop(0)


    @property
    def normalizing_amplitudes(self):
        '''
        Relative tone amplitudes of the resonators in use, in the same order as the tones
        written by write_resonator_tones. Stored per resonator in res_class
        (resonator.normalizing_amplitude), so save_res_class/load_res_class keep them.
        None if no resonator in use has a value. Resonators in use without a value
        (e.g. added after power tuning) get the median of the others.
        Note: assign a whole array, in-place changes like normalizing_amplitudes[3] *= 2 are lost.
        '''
        if self.res_class is None:
            return None
        amplitudes = [r.normalizing_amplitude for r in self.res_class.resonators if r.use == True]
        known = [a for a in amplitudes if a is not None]
        if len(known) == 0:
            return None
        if len(known) < len(amplitudes):
            fill = float(np.median(known))
            print("%d resonators in use have no normalizing amplitude, using the median %g"
                  % (len(amplitudes)-len(known), fill))
            amplitudes = [fill if a is None else a for a in amplitudes]
        return np.asarray(amplitudes, dtype = float)

    @normalizing_amplitudes.setter
    def normalizing_amplitudes(self, amplitudes):
        in_use = [r for r in self.res_class.resonators if r.use == True] if self.res_class is not None else []
        if amplitudes is None:
            for r in in_use:
                r.normalizing_amplitude = None
            return
        amplitudes = np.atleast_1d(np.asarray(amplitudes, dtype = float))
        if len(amplitudes) != len(in_use):
            raise ValueError("got %d normalizing amplitudes but %d resonators are in use"
                             % (len(amplitudes), len(in_use)))
        for r, a in zip(in_use, amplitudes):
            r.normalizing_amplitude = float(a)

    def write_resonator_tones(self,amplitude = None):
        frequencies = []
        for m in range(len(self.res_class.resonators)):
            if self.res_class.resonators[m].use == True:
                frequencies.append(self.res_class.resonators[m].frequency-self.lo_freq)

        normalizing_amplitudes = self.normalizing_amplitudes # read once, it is computed from res_class
        if amplitude is not None:
            if np.sum(amplitude)>0.8:
                amplitude = amplitude/np.sum(amplitude)*0.8
            print("Normalizing tone powers")
            self.set_frequencies(frequencies,amplitude)
        elif normalizing_amplitudes is not None:
            amplitude = normalizing_amplitudes
            if np.sum(amplitude)>0.8:
                amplitude = amplitude/np.sum(amplitude)*0.8
            print("Normalizing tone powers")
            self.set_frequencies(frequencies,amplitude)
        else:
            #print(0.8/len(frequencies))
            #print(np.isscalar(0.8/len(frequencies)))
            self.set_frequencies(frequencies,0.8/len(frequencies))

    def mask_by_separation(self,required_separation,mask_flags = False):
        '''
        turn off tones that are too close together
        '''
        last_active_frequency = None
        for resonator in sorted(self.res_class.resonators):
            if not last_active_frequency:#handle first res
                #print("First resonator")
                if not mask_flags:
                    last_active_frequency = sorted(self.res_class.resonators)[0].frequency
                    resonator.use = True
                elif len(resonator.flags)>0:
                    resonator.use = False
                else:
                    last_active_frequency = sorted(self.res_class.resonators)[0].frequency
                    resonator.use = True
            elif resonator.frequency<last_active_frequency+required_separation:
                print("Turning resonator off")
                resonator.use = False
            else:
                if not mask_flags:
                    print("Leaving resonator on")
                    resonator.use = True
                    last_active_frequency = resonator.frequency
                elif len(resonator.flags)>0:
                    resonator.use = False
                else:
                    resonator.use = True
                    last_active_frequency = resonator.frequency

    def mask_collisions(self,required_separation,mask_flags = False):
        '''                                                                                                                                                     
        turn off tones that are too close together                                                                                                              
        '''
        frequencies = np.asarray(self.res_class.all_frequencies())
        distance_left = np.abs(frequencies - np.roll(frequencies,-1))
        distance_right = np.abs(frequencies - np.roll(frequencies,1))
        for i, resonator in enumerate(self.res_class.resonators):
            if distance_left[i] < required_separation:
                resonator.use = False
                print(resonator.frequency,"Turning resonator off")
            elif distance_right[i] < required_separation:
                resonator.use = False
                print(resonator.frequency,"Turning resonator off")
            elif mask_flags and len(resonator.flags)>0:
                resonator.use = False
                print(resonator.frequency,"Turning resonator off")
            else:
                resonator.use = True
                print(resonator.frequency,"Turning resonator on")
   
                    
    def measure_temperatures(self):
        '''
        Temperatures and setpoints of the bath (Bluefors) and blackbody (Cryo-con) controllers, those that are
        configured. A reading that fails is recorded as its error message instead of stopping the measurement.
        '''
        def read(function):
            try:
                return function()
            except Exception as e:
                return "error: %r" % e
        temps = {}
        tc = self.bath_temperature_controller
        if tc is not None:
            def heater_settings():
                heaters = tc.get_heaters()
                matching = [h for h in heaters if h.get("heater_nr") == tc.heater]
                return matching[0] if matching else heaters[tc.heater - 1]
            heater = read(heater_settings)
            temps["bath_temperature_controller"] = {
                "channel": tc.channel,
                "temperature_K": read(tc.get_temp),
                "heater": tc.heater,
                "heater_active": heater.get("active") if isinstance(heater, dict) else heater,
                "setpoint_K": heater.get("setpoint") if isinstance(heater, dict) else heater,
                "heater_power_W": heater.get("power") if isinstance(heater, dict) else heater}
        bb = self.BB_temperature_controller
        if bb is not None:
            temps["BB_temperature_controller"] = {
                "channel": bb.channel,
                "temperature_K": read(bb.get_temp),
                "loop": bb.loop,
                "setpoint_K": read(bb.get_set_temp),
                "heater_output_percent": read(bb.get_heater_output)}
        if self.compressor is not None:
            data = read(self.compressor.get_data)
            if isinstance(data, dict):
                temps["compressor"] = {key: data[key] for key in
                                       ("operating_state_name", "compressor_on", "warning_state", "alarm_state",
                                        "helium_temp", "coolant_in_temp", "coolant_out_temp", "high_pressure",
                                        "low_pressure", "motor_current", "temperature_unit", "pressure_unit")}
            else:
                temps["compressor"] = {"error": data}
        return temps

    def get_metadata(self):
        '''readout settings (things that can be measured or reconfigured) as {table: {key: value}} for a TOML file'''
        def attenuation(attenuator):
            if attenuator is None:
                return None
            try:
                return attenuator.get_attenuation()
            except Exception as e:
                return "error: %r" % e
        def git_version():
            here = os.path.dirname(os.path.abspath(__file__))
            try:
                commit = subprocess.run(["git", "-C", here, "rev-parse", "--short", "HEAD"], capture_output = True,
                                        text = True, timeout = 5).stdout.strip()
                dirty = subprocess.run(["git", "-C", here, "status", "--porcelain", "-uno"], capture_output = True,
                                       text = True, timeout = 5).stdout.strip()
                return commit + ("-modified" if dirty else "")
            except Exception:
                return None
        real_freq_list = getattr(self, "real_freq_list", None)
        n_tones = len(real_freq_list) if real_freq_list is not None else 0
        return {
            "readout": {
                "ctrl": self.ctrl,
                "mode": self.mode,
                "average": self.average,
                "lo_freq_Hz": self.lo_freq,
                "n_tones": n_tones,
                "adc_sample_rate_Hz": getattr(self, "samplerate", None),
                "data_rate_Hz": self.data_rate, # full rate stream samples per second per tone
                "downsample": self.downsample, # samples averaged on the FPGA
                "downsampled_rate_Hz": self.data_rate/self.downsample,
                "merge": self.merge,
                "frontend_output": self.output,
                "cable_delay_tau_s": self.tau,
                "data_dir": self.data_dir,
                "folder_name": self.folder_name,
                "software_version": git_version(),
            },
            "attenuators": {
                "input_attenuator_serial": self.config["input_attenuator_serial"],
                "input_attenuation_dB": attenuation(self.input_attenuator),
                "output_attenuator_serial": self.config["output_attenuator_serial"],
                "output_attenuation_dB": attenuation(self.output_attenuator),
            },
        }

    def take_noise_set(self,fine_span = 100e3,stream_time= 60,full_rate_time = 1,average_time = 0.1,plot = True,retune = False,filename_suffix = "",downsampling=250,
                       compressor_off = False,compressor_off_wait = 10):
        '''
        Take an iq sweep and stream data and save everything in a new subfolder
            <data_dir>/<folder_name>/<timestamp>_noise_set<filename_suffix>/
        containing
            <timestamp>_iq_sweep.p
            <timestamp>_stream_downsampled.p  stream_time seconds averaged on the FPGA (self.downsample samples per point)
            <timestamp>_stream_full_rate.p    the first full_rate_time seconds at the full data rate
            <timestamp>_resonators.csv        the resonators (tones, flags, normalizing amplitudes)
            <timestamp>_metadata.toml         readout settings, attenuations, and bath/blackbody temperatures and
                                              setpoints at the start and end (see get_metadata, measure_temperatures)
        Both streams come from the same acquisition; the full rate file keeps its first full_rate_time seconds.
        The full rate file needs the raw stream (normal mode with
        self.average = True and merge > 1); in ttl mode there is no full rate data and that file is skipped.
        downsampling is only stored with the data in ttl mode, as before.
        compressor_off: stop the compressor (readout.compressor) for the stream only, wait compressor_off_wait s
        after it has stopped for the vibrations to die down, and turn it back on after the stream (also if the
        stream fails). The iq sweep is taken with the compressor running.
        Returns the folder name.
        '''
        timestr = time.strftime("%Y%m%d_%H%M%S")
        folder = os.path.join(self.data_dir, self.folder_name, timestr + "_noise_set" + filename_suffix)
        os.makedirs(folder, exist_ok = True)
        print("saving noise set to " + folder)
        def path(name):
            return os.path.join(folder, timestr + "_" + name + filename_suffix)
        temperatures_start = self.measure_temperatures()

        if retune:
            print("Taking tuning iq sweep")
            self.iq_sweep(fine_span,average_time = average_time,plot = False)
            self.retune_resonators()
        print("taking iq sweep")
        self.iq_sweep(fine_span,average_time = average_time,plot = False)
        data_io.write_iq_sweep_data(path("iq_sweep") + ".p", self.iq_sweep_freqs, self.iq_sweep_data)
        data_io.write_resonators_class(path("resonators") + ".csv", self.res_class)

        print("taking streaming data")
        if compressor_off:
            if self.compressor is None:
                raise ValueError("compressor_off = True but there is no compressor (compressor_ip in the config)")
            print("turning the compressor off")
            if not self.compressor.turn_off(wait = True):
                print("Warning: the compressor did not report stopped; streaming anyway")
            time.sleep(compressor_off_wait)
        try:
            stream_start = time.time()
            self.get_stream_data(stream_time)
            stream_end = time.time()
        finally:
            if compressor_off:
                print("turning the compressor back on")
                self.compressor.turn_on()
        if self.mode == 'ttl':
            # in ttl mode get_data returns the averaged data (with ttl) and no raw stream
            data_io.write_stream_data(path("stream_downsampled") + ".p", self.stream_frequencies, self.stream_data,
                                      ttl_data = self.ttl_data, downsampling = downsampling)
            print("ttl mode: no full rate data, skipping the full rate file")
        elif self.average:
            data_io.write_stream_data(path("stream_downsampled") + ".p", self.stream_frequencies, self.average_data,
                                      downsampling = self.downsample)
            n_full_rate = int(full_rate_time*self.data_rate)
            data_io.write_stream_data(path("stream_full_rate") + ".p", self.stream_frequencies,
                                      self.stream_data[:n_full_rate], downsampling = 1)
        else:
            # no FPGA averaging: only the full rate stream exists, save all of it
            data_io.write_stream_data(path("stream_full_rate") + ".p", self.stream_frequencies, self.stream_data,
                                      downsampling = 1)

        temperatures_end = self.measure_temperatures()
        metadata = {"noise_set": {
            "timestamp": timestr,
            "filename_suffix": filename_suffix,
            "fine_span_Hz": fine_span,
            "iq_sweep_points": self.iq_sweep_freqs.shape[0],
            "iq_sweep_average_time_s": average_time,
            "retune": retune,
            "stream_time_requested_s": stream_time,
            "full_rate_time_requested_s": full_rate_time,
            "stream_start": time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime(stream_start)),
            "stream_acquisition_duration_s": stream_end - stream_start,
            "stream_downsampled_points": self.stream_data.shape[0] if self.mode == 'ttl' else
                                         (self.average_data.shape[0] if self.average else 0),
            "stream_full_rate_points": 0 if self.mode == 'ttl' else
                                       (min(int(full_rate_time*self.data_rate), self.stream_data.shape[0])
                                        if self.average else self.stream_data.shape[0]),
            "ttl_downsampling": downsampling if self.mode == 'ttl' else None,
            "compressor_off_during_stream": compressor_off,
            "compressor_off_wait_s": compressor_off_wait if compressor_off else None,
        }}
        metadata.update(self.get_metadata())
        for name, values in temperatures_start.items():
            fixed = ("channel", "heater", "loop", "temperature_unit", "pressure_unit")
            metadata[name] = {key + ("" if key in fixed else "_start"): value for key, value in values.items()}
            metadata[name].update({key + "_end": value for key, value in temperatures_end.get(name, {}).items()
                                   if key not in fixed})
        data_io.write_metadata_toml(path("metadata") + ".toml", metadata)

        if plot:
            self.plot_iq_and_stream()
        return folder

    def wait_for_temperature(self, controller, setpoint, tolerance, settle_time, timeout = 3600, poll_time = 10,
                             name = "temperature"):
        '''
        Wait until controller.get_temp() stays within tolerance (K) of setpoint (K) for settle_time seconds.
        Gives up after timeout seconds with a warning. Returns True if it settled.
        '''
        start = time.time()
        in_tolerance_since = None
        while True:
            try:
                temp = controller.get_temp()
            except Exception as e:
                print("could not read %s: %r" % (name, e))
                temp = float("nan")
            now = time.time()
            if abs(temp - setpoint) <= tolerance:
                if in_tolerance_since is None:
                    in_tolerance_since = now
                if now - in_tolerance_since >= settle_time:
                    print("%s settled at %.4f K (setpoint %.4f K)" % (name, temp, setpoint))
                    return True
            else:
                in_tolerance_since = None
            if now - start > timeout:
                print("Warning: %s did not settle within %d s: %.4f K, setpoint %.4f K; continuing"
                      % (name, timeout, temp, setpoint))
                return False
            print("waiting for %s: %.4f K, setpoint %.4f K (%d s)" % (name, temp, setpoint, now - start))
            time.sleep(poll_time)

    def temp_noise_sweep(self, attn_powers = (0,), bath_temperatures = None, bb_temperatures = None,
                         input_attenuation = None, output_attenuation = None, max_attenuation = 63,
                         bath_tolerance = 0.002, bath_settle_time = 300,
                         bb_tolerance = 0.1, bb_settle_time = 600, settle_timeout = 3600,
                         sweep_name = "", retune = False, plot = False,
                         wide_retune_span = 1e6, wide_retune_npts = 201, skip_first_settle = False,
                         **noise_set_kwargs):
        '''
        Take a noise set (take_noise_set) at every combination of
            attn_powers:       dB relative to the current tone power, e.g. [0, -3, -6]. Changes fastest.
                               Lowering the tone power by x dB raises the input attenuation by x dB and lowers
                               the output attenuation by x dB, so the power reaching the readout stays the same.
            bath_temperatures: K, set on readout.bath_temperature_controller. None = leave the bath alone.
            bb_temperatures:   K, set on readout.BB_temperature_controller. None = leave the blackbody alone. Slowest.
        After each new temperature it waits until the temperature is within the tolerance of the setpoint for the
        settle time (giving up and continuing after settle_timeout s). The heater is turned on for a controller
        whose temperatures are given; setpoints are left at the last value at the end.
        input_attenuation / output_attenuation: dB at tone power 0; default the attenuators' current settings.
        The attenuations are restored at the end.
        Everything is saved in <data_dir>/<folder_name>/<timestamp>_temp_noise_sweep<sweep_name>/, one noise set
        folder per point (suffix e.g. _bb20.000K_bath0.150K_pwr-3.0dB), plus a sweep toml listing the points.
        After every bath or blackbody temperature change the tones are retuned automatically (no window) on a
        wide iq sweep of wide_retune_span Hz with wide_retune_npts points, at tone power 0; wide_retune_span = None
        skips this.
        retune: before each noise set, take a tuning iq sweep and retune the tones in the interactive window
        (blocks until you close it). Default False.
        plot: plot each noise set (blocks until the window is closed). Default False, so the sweep runs unattended.
        skip_first_settle: for the first point only, don't wait the settle times; it still waits until the
        temperatures are within tolerance (immediate if they are already there). Use it when the bath and blackbody
        are already sitting at the first temperatures.
        noise_set_kwargs go to take_noise_set (stream_time, full_rate_time, fine_span, average_time, ...).
        Returns the list of noise set folders.
        '''
        attn_powers = list(attn_powers)
        bath_list = [None] if bath_temperatures is None else list(bath_temperatures)
        bb_list = [None] if bb_temperatures is None else list(bb_temperatures)
        if bath_temperatures is not None and self.bath_temperature_controller is None:
            raise ValueError("bath_temperatures given but there is no bath_temperature_controller (bluefors_tc_ip)")
        if bb_temperatures is not None and self.BB_temperature_controller is None:
            raise ValueError("bb_temperatures given but there is no BB_temperature_controller (cryocon_address)")

        # check every attenuation is possible before starting
        if input_attenuation is None:
            input_attenuation = self.input_attenuator.get_attenuation()
        if output_attenuation is None:
            output_attenuation = self.output_attenuator.get_attenuation()
        for power in attn_powers:
            for name, attn in (("input", input_attenuation - power), ("output", output_attenuation + power)):
                if not 0 <= attn <= max_attenuation:
                    raise ValueError("tone power %g dB needs %s attenuation %g dB, outside 0 to %g dB "
                                     "(starting from input %g dB, output %g dB)" %
                                     (power, name, attn, max_attenuation, input_attenuation, output_attenuation))
        n_points = len(attn_powers)*len(bath_list)*len(bb_list)
        print("temp_noise_sweep: %d tone powers x %d bath x %d blackbody = %d noise sets" %
              (len(attn_powers), len(bath_list), len(bb_list), n_points))

        timestr = time.strftime("%Y%m%d_%H%M%S")
        original_folder_name = self.folder_name
        sweep_folder_name = os.path.join(original_folder_name, timestr + "_temp_noise_sweep" + sweep_name)
        folders = []
        points = []
        n = 0
        first_point = skip_first_settle
        try:
            self.folder_name = sweep_folder_name
            for bb_temp in bb_list:
                if bb_temp is not None:
                    print("setting blackbody to %g K" % bb_temp)
                    self.BB_temperature_controller.set_temp(bb_temp)
                    self.BB_temperature_controller.turn_heater_on()
                    self.wait_for_temperature(self.BB_temperature_controller, bb_temp, bb_tolerance,
                                              0 if first_point else bb_settle_time, settle_timeout,
                                              name = "blackbody")
                for bath_temp in bath_list:
                    if bath_temp is not None:
                        print("setting bath to %g K" % bath_temp)
                        self.bath_temperature_controller.set_temp(bath_temp)
                        self.bath_temperature_controller.turn_heater_on()
                        self.wait_for_temperature(self.bath_temperature_controller, bath_temp, bath_tolerance,
                                                  0 if first_point else bath_settle_time, settle_timeout,
                                                  name = "bath")
                    first_point = False
                    if (bath_temp is not None or bb_temp is not None) and wide_retune_span:
                        # the resonances move with temperature: find them again on a wide sweep at tone power 0
                        print("retuning on a %g kHz wide iq sweep" % (wide_retune_span/1e3))
                        self.input_attenuator.set_attenuation(input_attenuation)
                        self.output_attenuator.set_attenuation(output_attenuation)
                        self.iq_sweep(wide_retune_span, npts = wide_retune_npts, plot = False)
                        self.retune_resonators(interactive = False,find_min = True)
                    for power in attn_powers:
                        n += 1
                        self.input_attenuator.set_attenuation(input_attenuation - power)
                        self.output_attenuator.set_attenuation(output_attenuation + power)
                        suffix = ""
                        if bb_temp is not None:
                            suffix += "_bb%.3fK" % bb_temp
                        if bath_temp is not None:
                            suffix += "_bath%.3fK" % bath_temp
                        suffix += "_pwr%.1fdB" % power
                        print("\n[%d/%d] blackbody %s, bath %s, tone power %+g dB (input %g dB, output %g dB)" %
                              (n, n_points, bb_temp, bath_temp, power, input_attenuation - power,
                               output_attenuation + power))
                        folder = self.take_noise_set(filename_suffix = suffix, retune = retune, plot = plot,
                                                     **noise_set_kwargs)
                        folders.append(folder)
                        points.append((bb_temp, bath_temp, power, os.path.basename(folder)))
        finally:
            self.folder_name = original_folder_name
            self.input_attenuator.set_attenuation(input_attenuation)
            self.output_attenuator.set_attenuation(output_attenuation)
            # list of what was taken (also after an interruption)
            sweep_dir = os.path.join(self.data_dir, sweep_folder_name)
            if points:
                data_io.write_metadata_toml(os.path.join(sweep_dir, timestr + "_temp_noise_sweep" + sweep_name + ".toml"), {
                    "temp_noise_sweep": {
                        "attn_powers_dB": attn_powers,
                        "bath_temperatures_K": [] if bath_temperatures is None else list(bath_temperatures),
                        "bb_temperatures_K": [] if bb_temperatures is None else list(bb_temperatures),
                        "input_attenuation_at_0dB": input_attenuation,
                        "output_attenuation_at_0dB": output_attenuation,
                        "points_planned": n_points,
                        "points_taken": len(points),
                        "wide_retune_span_Hz": wide_retune_span if wide_retune_span else 0,
                        "interactive_retune": retune,
                        "skip_first_settle": skip_first_settle},
                    "points": {
                        "bb_temperature_K": [p[0] if p[0] is not None else float("nan") for p in points],
                        "bath_temperature_K": [p[1] if p[1] is not None else float("nan") for p in points],
                        "attn_power_dB": [p[2] for p in points],
                        "noise_set": [p[3] for p in points]}})
        return folders
        

    def save_noise_set_filenames(self,filenames,filename_suffix): # AnV
        timestr = time.strftime("%Y%m%d_%H%M%S")
        save_filename = self.data_dir + "/" + self.folder_name +"/"+timestr+"_noise_set_filenames"+filename_suffix+".txt"
        data_io.write_filename_set(save_filename,filenames)
        

    def fit_cable_delay(self,plot = True):
        if list(self.vna_data):
            phase = np.arctan2(np.real(self.vna_data),np.imag(self.vna_data))
            self.tau,phase_gradient = cal.fit_cable_delay_from_slope(self.vna_freqs,phase,plot = plot)
            print("tau = "+str(self.tau))
        else:
            print("No VNA data found")


    def power_sweep(self,max_attenuation,min_attenuation,attenuation_step,span=100*10**3,npts = 101,
                    average_time = 0.7,output_attenuation = None,plot = False,pause_between_powers =1 ):
        '''
        do iq sweeps at different power levels to find bifurcation power levels
        output_attenutaion should be set to a single value that is good is at 
        halfway between max and min attenuation
        '''
        n_attn_levels = int((max_attenuation-min_attenuation)/attenuation_step)+1
        attn_levels = np.linspace(max_attenuation,min_attenuation,n_attn_levels)
        n_res = len(self.chanlist)
        self.power_sweep_iq_data = np.zeros((npts,n_res,n_attn_levels),dtype = 'complex')
        self.power_sweep_iq_freqs = np.zeros((npts,n_res,n_attn_levels)) 
        if output_attenuation is not None:
            if self.output_attenuator is not None:
                attn_levels_output = attn_levels[::-1]-(attn_levels[len(attn_levels)//2]-output_attenuation)
            else:
                print("No output attenuator connected do not specify output_attenuation")
                return
        else:
            if self.output_attenuator is not None: # best guess
                output_attenuation = self.output_attenuator.get_attenuation()
                attn_levels_output = attn_levels[::-1]-(attn_levels[len(attn_levels)//2]-output_attenuation)
        if self.output_attenuator is not None:
            index_lt_zero = np.where(attn_levels_output<0)
            attn_levels_output[index_lt_zero] = 0
            
        filenames = []
        pbar = tqdm(range(0,n_attn_levels),ascii = self.pbar_ascii)
        initial_input_attenuation = self.input_attenuator.get_attenuation()
        if self.output_attenuator is not None:
            initial_output_attenuation = self.output_attenuator.get_attenuation()
        for k in pbar:
            self.input_attenuator.set_attenuation(attn_levels[k])
            input_attenuation = self.input_attenuator.get_attenuation()
            if self.output_attenuator is not None:
                self.output_attenuator.set_attenuation(attn_levels_output[k])
                output_attenuation = self.output_attenuator.get_attenuation()
                pbar.set_description("Input Attenuation = "+str(input_attenuation)+" Output_attenaution = " +\
                      str(output_attenuation))
            else:
                pbar.set_description("Input Attenuation = "+str(input_attenuation))
            time.sleep(pause_between_powers)
            self.iq_sweep(span,npts,average_time,plot = False,leave = False)
            self.power_sweep_iq_data[:,:,k] = self.iq_sweep_data
            self.power_sweep_iq_freqs[:,:,k] = self.iq_sweep_freqs
            filenames.append(self.save_iq_data())
        self.attn_levels = attn_levels
        self.save_power_sweep_filenames(filenames,attn_levels)
        self.input_attenuator.set_attenuation(initial_input_attenuation)
        if self.output_attenuator is not None:
            self.output_attenuator.set_attenuation(initial_output_attenuation)


    def dac_power_sweep(self,max_attenuation,min_attenuation,attenuation_step,span=100*10**3,npts = 101,
                         average_time = 0.1,output_attenuation = None,plot = False,pause_between_powers =1 ):
        '''                           
        same as power sweep but we are not going to use the output attenuator instead we are just going 
        to change the power by scaling the daq wave form
        do iq sweeps at different power levels to find bifurcation power levels                             
        halfway between max and min attenuation                                           
        '''
        n_attn_levels = int((max_attenuation-min_attenuation)/attenuation_step)+1
        attn_levels = np.linspace(max_attenuation,min_attenuation,n_attn_levels)
        voltage_scale = 10**(-attn_levels/20)
        n_res = len(self.chanlist)
        self.power_sweep_iq_data = np.zeros((npts,n_res,n_attn_levels),dtype = 'complex')
        self.power_sweep_iq_freqs = np.zeros((npts,n_res,n_attn_levels))
        if output_attenuation is not None:
            if self.output_attenuator is not None:
                attn_levels_output = attn_levels[::-1]-(attn_levels[len(attn_levels)//2]-output_attenuation)
            else:
                print("No output attenuator connected do not specify output_attenuation")
                return
        else:
            if self.output_attenuator is not None: # best guess                                                                         
                output_attenuation = self.output_attenuator.get_attenuation()
                attn_levels_output = attn_levels[::-1]-(attn_levels[len(attn_levels)//2]-output_attenuation)
        if self.output_attenuator is not None:
            index_lt_zero = np.where(attn_levels_output<0)
            attn_levels_output[index_lt_zero] = 0

        filenames = []
        pbar = tqdm(range(0,n_attn_levels),ascii = self.pbar_ascii)
        initial_input_attenuation = 0#self.input_attenuator.get_attenuation()
        if self.output_attenuator is not None:
            initial_output_attenuation = self.output_attenuator.get_attenuation()
        self.write_resonator_tones()
        for k in pbar:
            self.write_scaled_frequencies(scale = voltage_scale[k])
            #self.input_attenuator.set_attenuation(attn_levels[k])
            input_attenuation = self.input_attenuator.get_attenuation()
            if self.output_attenuator is not None:
                self.output_attenuator.set_attenuation(attn_levels_output[k])
                output_attenuation = self.output_attenuator.get_attenuation()
                pbar.set_description("Input Attenuation = "+str(attn_levels[k])+" Output_attenaution = " +\
                      str(output_attenuation))
            else:
                pbar.set_description("Input Attenuation = "+str(attn_levels[k]))
            time.sleep(pause_between_powers)
            self.iq_sweep(span,npts,average_time,plot = False,leave = False)
            self.power_sweep_iq_data[:,:,k] = self.iq_sweep_data
            self.power_sweep_iq_freqs[:,:,k] = self.iq_sweep_freqs
            filenames.append(self.save_iq_data())
        self.attn_levels = attn_levels
        self.save_power_sweep_filenames(filenames,attn_levels)
        self.input_attenuator.set_attenuation(initial_input_attenuation)
        if self.output_attenuator is not None:
            self.output_attenuator.set_attenuation(initial_output_attenuation)            
        
    def save_power_sweep_filenames(self,filenames,attn_levels):
        timestr = time.strftime("%Y%m%d_%H%M%S")
        save_filename = self.data_dir+"/"+timestr+"_power_sweep_filenames.txt"
        data_io.write_filename_set(save_filename,filenames,attn_levels)

    def load_power_sweep_data(self,input_filename_of_filenames = None):
        if not input_filename_of_filenames:
            list_of_files = glob.glob(self.data_dir+'/*'+"_power_sweep_filenames.txt")
            latest_file = max(list_of_files, key=os.path.getctime)
            filenames,self.attn_levels  = data_io.read_filename_set(latest_file)
            print(self.attn_levels)
            print(filenames)
        else:
            try:
                filenames,self.attn_levels = data_io.read_filename_set(input_filename_of_filenames)
            except:
                print("could not read file: "+input_filename_of_filenames)
                if not os.path.exists(filename):
                    print(input_filename_of_filenames+" does not seem to exist")
                    return
                else:
                    print("error with file "+input_filename_of_filenames)
                    return
        self.attn_levels = np.asarray(self.attn_levels,dtype = 'float')
        n_attn_levels = len(filenames)
        self.load_iq_data(filenames[0])
        self.power_sweep_iq_data = np.zeros((self.iq_sweep_data.shape[0],self.iq_sweep_data.shape[1],n_attn_levels),dtype = 'complex')
        self.power_sweep_iq_freqs = np.zeros((self.iq_sweep_data.shape[0],self.iq_sweep_data.shape[1],n_attn_levels))
        self.power_sweep_iq_data[:,:,0] = self.iq_sweep_data
        self.power_sweep_iq_freqs[:,:,0] = self.iq_sweep_freqs
        for k in range(1,n_attn_levels):
            self.load_iq_data(filenames[k])
            self.power_sweep_iq_data[:,:,k] = self.iq_sweep_data
            self.power_sweep_iq_freqs[:,:,k] = self.iq_sweep_freqs
            
    @staticmethod
    def remove_cable_delay_from_fit(fit, tau):
        '''
        Express a nonlinear IQ fit (submm Fit) in the cable delay corrected frame,
        z_corr = z*exp(2j*pi*f*tau), the same correction as cal.remove_cable_delay.
        The model is identical in both frames: only (i0, q0) rotate by exp(2j*pi*f0*tau) and tau becomes 0,
        so fr, Qr, amp, phi, a, Qi, Qc and chi squared are unchanged.
        '''
        def convert(res):
            rotated = (res.i0 + 1j*res.q0)*np.exp(2j*np.pi*res.f0*tau)
            return res._replace(i0 = rotated.real, q0 = rotated.imag, tau = 0.0)

        result = convert(fit.result)
        popt = np.array(fit.popt, dtype = float)
        popt[5], popt[6], popt[7] = result.i0, result.q0, 0.0
        # the guess was evaluated with the fixed tau, so convert it with that tau too
        guess = None if fit.guess is None else convert(fit.guess._replace(tau = tau))
        return fit._replace(result = result, guess = guess, popt = popt,
                            z_data = fit.z_data*np.exp(2j*np.pi*fit.f_data*tau))

    def fit_iq_sweep(self,plot = True):
        if self.iq_sweep_data is not None:
            if self.res_class is not None:
                center_freqs = []
                for resonator in self.res_class.resonators:
                    center_freqs.append(resonator.frequency)
            else:
                center_freqs = None

            # fit the raw data with tau fixed (the fitter's starting guess is most robust there),
            # then express the fits in the cable delay corrected frame: same fr, Qr, a, Qi, Qc, only
            # i0, q0 rotate and tau becomes 0, so plot_iq_sweep_fits shows the corrected data
            # (identical to self.iq_sweep_data_corr)
            self.res_set = res_fit.fit_nonlinear_iq_multi(self.iq_sweep_freqs,
                                                                   self.iq_sweep_data,
                                                                   tau = self.tau,
                                                                   center_freqs = np.asarray(center_freqs),
                                                                   fit_overlap = 1/3.)
            if self.tau is not None:
                corrected_fits = [self.remove_cable_delay_from_fit(self.res_set._fit_results[result], self.tau)
                                  for result in self.res_set]
                self.res_set = res_fit.ResSet(res_fits = corrected_fits, verbose = False)
            if plot:
                self.plot_iq_sweep_fits()
        else:
            print("No iq sweep data found")

    def fit_power_sweep(self):
        if self.power_sweep_iq_data is not None:
            self.power_sweep_iq_fits = np.zeros((self.power_sweep_iq_data.shape[1],self.power_sweep_iq_data.shape[2],9))
            self.power_sweep_fit_iq_data = np.zeros(self.power_sweep_iq_data.shape,dtype=complex)
            if self.res_class is not None:
                center_freqs = []
                for resonator in self.res_class.resonators:
                    center_freqs.append(resonator.frequency)
                center_freqs = np.asarray(center_freqs)
            else:
                center_freqs = None
            for k in tqdm(range(0,self.power_sweep_iq_data.shape[2]),ascii = self.pbar_ascii):
                res_set = res_fit.fit_nonlinear_iq_multi(self.power_sweep_iq_freqs[:,:,k],
                                                           self.power_sweep_iq_data[:,:,k],
                                                           tau = self.tau,center_freqs = center_freqs,
                                                           verbose = False)
                for m, result in enumerate(res_set):
                    self.power_sweep_iq_fits[m,k,:] = result[0:9]
                    self.power_sweep_fit_iq_data[:,m,k] = res_set._fit_results[result].z_fit()
        else:
            print("No power sweep data found")
                
    def tune_powers(self):
        if self.power_sweep_iq_fits is not None:
            self.picked_power_levels,self.normalizing_amplitudes = \
            tune_resonators.tune_resonance_power(self.power_sweep_iq_freqs,
                                                 self.power_sweep_iq_data,
                                                 self.attn_levels,
                                                 fitted_a_iq = self.power_sweep_iq_fits[:,:,4],
                                                 z_fit_mag = self.power_sweep_fit_iq_data**2,
                                                 z_fit_iq = self.power_sweep_fit_iq_data)
        else:
            print("Run fitting over power sweep first")
            
    def plot_iq_sweep_fits(self):
        if self.iq_sweep_data is not None:
            if self.res_set is not None:
                ip  = self.res_set.plot(flags = self.current_flags())
                self.update_flags(ip.flags)
            else:
                print("No fit data found")
        else:
            print("No iq data found")

    def current_flags(self):
        if len(self.res_class.resonators) > 0:
            current_flags = []
            for resonator in self.res_class.resonators:
                if resonator.use:
                    current_flags.append(resonator.flags)
            return current_flags
        else:
            print("no resonator class found")
            return None

    def update_flags(self,flags):
        if self.res_class is not None and len(flags) > 0:
            for i, resonator in enumerate(self.res_class.resonators):
                if resonator.use:
                    resonator.flags = flags[i]
        else:
            print("no resonator class found or no flags found")

            
    def quick_power_tune(self,range_limit =10):
        if self.normalizing_amplitudes is None:
            self.normalizing_amplitudes = np.ones(self.iq_sweep_data.shape[1])
        pow_factor = []
        for i, fit in enumerate(self.res_set):
            if fit.a >0.1:
                pow_factor.append(0.5/fit.a)
            else:
                pow_factor.append(5) # if two low turn up power by 3dB
        pow_factor = np.asarray(pow_factor)
        median_pow_factor = np.median(pow_factor)
        index_high = np.where(pow_factor>median_pow_factor*np.sqrt(range_limit))
        pow_factor[index_high] = median_pow_factor*range_limit
        self.normalizing_amplitudes = self.normalizing_amplitudes*np.sqrt(pow_factor)

    def monitor(self,span = 100e3,average_time = 0.1,mode = "continuous"):
        '''
        A function for monitoring the signal in real time
        probably should make put this in a seperate file as it own class
        '''
        self.iq_sweep(span = span,plot = False)
        self.cal_dict = am.calibrate_multi(self.iq_sweep_freqs,self.iq_sweep_data,tau = self.tau,plot = False)

        self.monitor_fig = plt.figure(figsize = (12,8))
        self.monitor_ax_iq = self.monitor_fig.add_subplot(221)
        self.monitor_ax_iq.set_aspect('equal')
        self.monitor_ax_df_over_f = self.monitor_fig.add_subplot(222)
        self.monitor_ax_all_df_over_f = self.monitor_fig.add_subplot(212)
        
        self.curr_m = 0
        def on_key_press(event):
            if event.key == 'left':
                if self.curr_m != 0:
                    self.curr_m = self.curr_m -1
                else:
                    self.curr_m = int(self.iq_sweep_freqs.shape[1]-1)
            if event.key == 'right':
                if self.curr_m != int(self.iq_sweep_freqs.shape[1]-1):
                    self.curr_m = self.curr_m +1
                else:
                    self.curr_m = 0
        self.monitor_fig.canvas.mpl_connect('key_press_event', on_key_press)
        x_data = []
        y_data = []
        self.monitor_df_over_f, = self.monitor_ax_df_over_f.plot(x_data, y_data, '-')
        self.monitor_iq_sweep, = self.monitor_ax_iq.plot(np.real(self.cal_dict['fine_corr'][:,0]),
                                                         np.imag(self.cal_dict['fine_corr'][:,0]),'-o')
        #self.interval = interval
        self.monitor_ax_df_over_f.set_title('df/f Resonator 0')
        self.monitor_ax_df_over_f.set_xlabel('time (s)')
        self.monitor_ax_df_over_f.set_ylabel('df/f')

        self.monitor_ax_all_df_over_f.set_xlabel('Resonator index')
        self.monitor_ax_all_df_over_f.set_ylabel('df/f')
        

        stream_len = self.bytes_to_read(average_time)
        alldata_array = self.get_data(stream_len,verbose = False)
        self.then = time.time()
        self.times = np.zeros(1)
        self.iq_data_w_time = np.zeros(alldata_array.shape[1])
        self.iq_df_over_f_w_time = np.zeros(alldata_array.shape[1])
        if mode != "continuous":
            self.all_z_corr = np.zeros(alldata_array.shape[1],dtype = 'complex')
        else:
            self.all_z_corr = np.zeros(alldata_array.shape,dtype = 'complex')
        for m in range(0,alldata_array.shape[1]):
            if mode == "continuous":
                z = np.mean(alldata_array[:,m])
            else:
                z = alldata_array[:,m]
            z_corr = cal.remove_cable_delay(self.iq_sweep_freqs[self.iq_sweep_freqs.shape[0]//2,m],z,self.tau)
            z_corr = z_corr - self.cal_dict['circle_fit'][m,0] -1j*self.cal_dict['circle_fit'][m,1]
            z_corr = z_corr*np.exp(-1j*self.cal_dict['circle_fit'][m,-1])
            self.all_z_corr[m] = z_corr
            self.iq_data_w_time[m] = self.cal_dict['interp_functions'][m](np.arctan2(np.real(z_corr),np.imag(z_corr)))
        #y_data.append(self.iq_data_w_time[curr_m])
        self.monitor_iq_point, = self.monitor_ax_iq.plot(np.real(self.all_z_corr[0]),np.imag(self.all_z_corr[0]),"*")
        self.monitor_all_df_over_f, = self.monitor_ax_all_df_over_f.plot(np.arange(0,len(self.iq_df_over_f_w_time)),
                                                                         self.iq_df_over_f_w_time,"o")
        self.monitor_all_df_over_f_highlight, = self.monitor_ax_all_df_over_f.plot(0,self.iq_df_over_f_w_time[0],'o')
        
        def update(frame):
            self.times = np.append(self.times,time.time()-self.then)
            alldata_array = self.get_data(stream_len,verbose = False)
            iq_data_w_time_temp = np.zeros(alldata_array.shape[1])
            for m in range(0,alldata_array.shape[1]):
                z =	np.mean(alldata_array[:,m])
                z_corr = cal.remove_cable_delay(self.iq_sweep_freqs[self.iq_sweep_freqs.shape[0]//2,m],z,self.tau)
                z_corr = z_corr - self.cal_dict['circle_fit'][m,0] -1j*self.cal_dict['circle_fit'][m,1]
                z_corr = z_corr*np.exp(-1j*self.cal_dict['circle_fit'][m,-1])
                self.all_z_corr[m] = z_corr
                iq_data_w_time_temp[m] = self.cal_dict['interp_functions'][m](np.arctan2(np.real(z_corr),np.imag(z_corr)))

            self.iq_data_w_time = np.vstack((self.iq_data_w_time,iq_data_w_time_temp))
            self.iq_df_over_f_w_time = (self.iq_data_w_time-self.iq_data_w_time[0,:])/self.iq_data_w_time[0,:]

                                 
            self.monitor_df_over_f.set_data(self.times,self.iq_df_over_f_w_time[:,self.curr_m] )

            # all df over f plot
            self.monitor_all_df_over_f.set_data(np.arange(0,self.iq_df_over_f_w_time.shape[1]),
                                                self.iq_df_over_f_w_time[-1,:])
            self.monitor_all_df_over_f_highlight.set_data(self.curr_m,self.iq_df_over_f_w_time[-1,self.curr_m])

            # iq circle plot
            self.monitor_iq_sweep.set_data(np.real(self.cal_dict['fine_corr'][:,self.curr_m]),
                                           np.imag(self.cal_dict['fine_corr'][:,self.curr_m]))
            self.monitor_iq_point.set_data(np.real(self.all_z_corr[self.curr_m]),np.imag(self.all_z_corr[self.curr_m]))
            
            self.monitor_ax_df_over_f.relim()
            self.monitor_ax_df_over_f.autoscale_view()

            self.monitor_ax_all_df_over_f.set_ylim(np.min(self.iq_df_over_f_w_time),np.max(self.iq_df_over_f_w_time))
            #self.monitor_ax_all_df_over_f.autoscale_view()

            self.monitor_ax_iq.relim()
            self.monitor_ax_iq.autoscale_view()
            #plt.plot(x_data, y_data, '-', color='blue')
            self.monitor_ax_df_over_f.set_title('df/f Resonator '+str(self.curr_m))
            return self.monitor_df_over_f,
        self.monitor_iq_sweep,
        self.monitor_iq_point,
        self.monitor_all_df_over_f,
        self.monitor_all_df_over_f_highlight

 
        animation = FuncAnimation(self.monitor_fig, update)
        plt.show()
